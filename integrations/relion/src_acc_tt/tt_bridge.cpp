#ifdef _TT_ENABLED

#include "src/acc/tt/tt_bridge.h"

#include <Python.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

// One interpreter per process. RELION runs one MPI rank per card, so one interpreter per card.
//
// Only initialisation is mutexed. The call itself is not: PyGILState_Ensure already serialises the
// Python bytecode, and the tensor work underneath releases the GIL, so RELION's TBB worker threads
// overlap inside the heavy part. An earlier version held a std::mutex across the whole call, which
// serialised the threads a second time and independently of the GIL.

namespace
{
	std::mutex g_init_mutex;
	bool g_tried  = false;                  // init attempted, guarded by g_init_mutex
	std::atomic<bool> g_usable{false};      // read on every call, so atomic
	std::atomic<bool> g_fine_usable{false}; // separate: a fine-side bug must not silently switch
	                                        // the coarse arm back to CPU mid-refinement
	PyObject *g_diff2 = nullptr;            // set once under g_init_mutex, read-only after
	PyObject *g_diff2f = nullptr;
	std::atomic<PyObject*> g_cand{nullptr}; // diff2_coarse_cand, null when the window is off or the entry is absent
	std::atomic<long> g_cand_handled{0};
	std::atomic<long> g_cand_declined{0};
	std::atomic<long> g_cand_n{0};
	std::atomic<long> g_handled{0};
	std::atomic<long> g_declined{0};
	std::atomic<long> g_fine_handled{0};
	std::atomic<long> g_fine_declined{0};

	bool g_check = false;                   // TT_RELION_CHECK, read once at init
	long   g_res_flushed = 0;               // g_res_n at the last flush, guarded by g_res_mutex

	// TT_RELION_CHECK only. diff2Fine stashes its own answer here and declines; diff2FineCheck
	// grades it against RELION's once RELION's kernel has run. Thread-local because RELION calls
	// the kernel from every one of its --j worker threads.
	thread_local std::vector<float> t_ours;
	thread_local bool t_ours_valid = false;

	std::mutex g_res_mutex;
	double g_res_max = 0.0;                 // max |ours - relion| / |relion|
	long   g_res_n = 0;
	long   g_res_exact = 0;                 // entries that came out bit-identical anyway
	long   g_res_bucket[10] = {0};          // count by floor(-log10(relative residual))

	void reportResidualLocked()
	{
		std::fprintf(stderr, "TTBridge: fine residual n=%ld bit_identical=%ld max_rel=%.3e\n",
		             g_res_n, g_res_exact, g_res_max);
		std::fprintf(stderr, "TTBridge: fine residual by -log10(rel):");
		for (int k = 0; k < 10; k++) std::fprintf(stderr, " %d:%ld", k, g_res_bucket[k]);
		std::fprintf(stderr, "\n");
		std::fflush(stderr);
	}

	// Returns true when the Python entry points are ready to call.
	bool ensureReady()
	{
		if (g_usable.load(std::memory_order_acquire))
			return true;
		std::lock_guard<std::mutex> lock(g_init_mutex);
		if (g_tried)
			return g_usable.load(std::memory_order_acquire);
		g_tried = true;

		const char *chk = std::getenv("TT_RELION_CHECK");
		g_check = (chk != nullptr && chk[0] != '\0' && !(chk[0] == '0' && chk[1] == '\0'));

		if (!Py_IsInitialized())
		{
			Py_InitializeEx(0);          // 0: do not install signal handlers, RELION owns them
			if (!Py_IsInitialized())
			{
				std::fprintf(stderr, "TTBridge: Py_InitializeEx failed, falling back to CPU\n");
				return false;
			}
			PyEval_SaveThread();         // drop the GIL the main thread now holds
		}

		PyGILState_STATE gil = PyGILState_Ensure();
		PyObject *mod = PyImport_ImportModule("tt_relion.relion");
		if (mod == nullptr)
		{
			std::fprintf(stderr, "TTBridge: cannot import tt_relion.relion "
			                     "(is PYTHONPATH set to the tt-bio checkout?)\n");
			PyErr_Print();
			PyGILState_Release(gil);
			return false;
		}
		PyObject *fn = PyObject_GetAttrString(mod, "diff2_coarse");
		PyObject *fnf = PyObject_GetAttrString(mod, "diff2_fine");
		PyErr_Clear();                   // a tt_bio without the fine entry point is not an error
		const char *win = std::getenv("TT_RELION_CAND_WINDOW");
		PyObject *fnc = (win != nullptr && std::atof(win) > 0.) ? PyObject_GetAttrString(mod, "diff2_coarse_cand") : nullptr;
		PyErr_Clear();                   // nor is one without the candidate entry point
		Py_DECREF(mod);
		if (fn == nullptr || !PyCallable_Check(fn))
		{
			std::fprintf(stderr, "TTBridge: tt_relion.relion.diff2_coarse missing\n");
			PyErr_Print();
			Py_XDECREF(fn);
			Py_XDECREF(fnf);
			Py_XDECREF(fnc);
			PyGILState_Release(gil);
			return false;
		}
		if (fnc != nullptr && !PyCallable_Check(fnc))
		{
			Py_DECREF(fnc);
			fnc = nullptr;
		}
		PyGILState_Release(gil);
		g_diff2 = fn;
		g_cand.store(fnc, std::memory_order_release);
		g_usable.store(true, std::memory_order_release);
		if (fnf != nullptr && PyCallable_Check(fnf))
		{
			g_diff2f = fnf;
			g_fine_usable.store(true, std::memory_order_release);
		}
		else
		{
			Py_XDECREF(fnf);
			std::fprintf(stderr, "TTBridge: tt_relion.relion.diff2_fine missing, "
			                     "the fine pass stays on RELION's own kernel\n");
		}
		std::fprintf(stderr, "TTBridge: tt_relion.relion loaded (fine=%s check=%s candidates=%s)\n",
		             g_fine_usable.load() ? "yes" : "no", g_check ? "yes" : "no", fnc ? "yes" : "no");
		std::atexit(&TTBridge::report);  // nothing else calls it, and the no-op trap needs the line
		return true;
	}
}

namespace TTBridge
{

bool diff2Coarse(
		const float *mdlComplex,
		int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
		int maxR, int maxR2_padded, float padding_factor,
		int imgX, int imgY,
		const float *eulers,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag, const float *corr_img,
		float *diff2s,
		long orientation_num, long translation_num, long image_size)
{
	if (!ensureReady())
	{
		g_declined.fetch_add(1);
		return false;
	}

	PyGILState_STATE gil = PyGILState_Ensure();

	const long nvox = (long)mdlX * (long)mdlY * (long)mdlZ;
	const Py_ssize_t f = (Py_ssize_t)sizeof(float);

	PyObject *a_mdl  = PyMemoryView_FromMemory((char*)mdlComplex, nvox * 2 * f, PyBUF_READ);
	PyObject *a_eul  = PyMemoryView_FromMemory((char*)eulers,     orientation_num * 9 * f, PyBUF_READ);
	PyObject *a_tx   = PyMemoryView_FromMemory((char*)trans_x,    translation_num * f, PyBUF_READ);
	PyObject *a_ty   = PyMemoryView_FromMemory((char*)trans_y,    translation_num * f, PyBUF_READ);
	PyObject *a_re   = PyMemoryView_FromMemory((char*)Fimg_real,  image_size * f, PyBUF_READ);
	PyObject *a_im   = PyMemoryView_FromMemory((char*)Fimg_imag,  image_size * f, PyBUF_READ);
	PyObject *a_corr = PyMemoryView_FromMemory((char*)corr_img,   image_size * f, PyBUF_READ);
	PyObject *a_out  = PyMemoryView_FromMemory((char*)diff2s,
	                                           orientation_num * translation_num * f, PyBUF_WRITE);

	PyObject *res = nullptr;
	if (a_mdl && a_eul && a_tx && a_ty && a_re && a_im && a_corr && a_out)
		res = PyObject_CallFunction(g_diff2, "OOOOOOOOiiiiiiifiilll",
				a_mdl, a_eul, a_tx, a_ty, a_re, a_im, a_corr, a_out,
				mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
				(double)padding_factor, imgX, imgY,
				orientation_num, translation_num, image_size);

	Py_XDECREF(a_mdl); Py_XDECREF(a_eul); Py_XDECREF(a_tx); Py_XDECREF(a_ty);
	Py_XDECREF(a_re);  Py_XDECREF(a_im);  Py_XDECREF(a_corr); Py_XDECREF(a_out);

	bool handled = false;
	if (res == nullptr)
	{
		// A Python-side failure is a bug, not a shape we decline. Print it once and stop trying, so
		// the run finishes on the CPU path instead of drowning the log.
		PyErr_Print();
		std::fprintf(stderr, "TTBridge: diff2_coarse raised, disabling the device path\n");
		g_usable.store(false, std::memory_order_release);
	}
	else
	{
		handled = PyObject_IsTrue(res) == 1;
		Py_DECREF(res);
	}
	PyGILState_Release(gil);

	if (handled) g_handled.fetch_add(1); else g_declined.fetch_add(1);
	return handled;
}

bool candOn()
{
	return ensureReady() && g_cand.load(std::memory_order_acquire) != nullptr && !g_check;
}

long diff2CoarseCand(
		const float *mdlComplex,
		int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
		int maxR, int maxR2_padded, float padding_factor,
		int imgX, int imgY,
		const float *eulers,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag, const float *corr_img,
		const float *lo, const float *lt,
		unsigned long *idx, float *val, long cap, double *best,
		long orientation_num, long translation_num, long image_size)
{
	PyObject *fn = ensureReady() && !g_check ? g_cand.load(std::memory_order_acquire) : nullptr;
	if (fn == nullptr || !g_usable.load(std::memory_order_acquire))
		return -1;

	PyGILState_STATE gil = PyGILState_Ensure();

	const long nvox = (long)mdlX * (long)mdlY * (long)mdlZ;
	const Py_ssize_t f = (Py_ssize_t)sizeof(float);

	PyObject *a_mdl  = PyMemoryView_FromMemory((char*)mdlComplex, nvox * 2 * f, PyBUF_READ);
	PyObject *a_eul  = PyMemoryView_FromMemory((char*)eulers,     orientation_num * 9 * f, PyBUF_READ);
	PyObject *a_tx   = PyMemoryView_FromMemory((char*)trans_x,    translation_num * f, PyBUF_READ);
	PyObject *a_ty   = PyMemoryView_FromMemory((char*)trans_y,    translation_num * f, PyBUF_READ);
	PyObject *a_re   = PyMemoryView_FromMemory((char*)Fimg_real,  image_size * f, PyBUF_READ);
	PyObject *a_im   = PyMemoryView_FromMemory((char*)Fimg_imag,  image_size * f, PyBUF_READ);
	PyObject *a_corr = PyMemoryView_FromMemory((char*)corr_img,   image_size * f, PyBUF_READ);
	PyObject *a_lo   = PyMemoryView_FromMemory((char*)lo,         orientation_num * f, PyBUF_READ);
	PyObject *a_lt   = PyMemoryView_FromMemory((char*)lt,         translation_num * f, PyBUF_READ);
	PyObject *a_idx  = PyMemoryView_FromMemory((char*)idx, cap * (Py_ssize_t)sizeof(unsigned long), PyBUF_WRITE);
	PyObject *a_val  = PyMemoryView_FromMemory((char*)val, cap * f, PyBUF_WRITE);

	PyObject *res = nullptr;
	if (a_mdl && a_eul && a_tx && a_ty && a_re && a_im && a_corr && a_lo && a_lt && a_idx && a_val)
		res = PyObject_CallFunction(fn, "OOOOOOOOOOOiiiiiiifiilll",
				a_mdl, a_eul, a_tx, a_ty, a_re, a_im, a_corr, a_lo, a_lt, a_idx, a_val,
				mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
				(double)padding_factor, imgX, imgY,
				orientation_num, translation_num, image_size);

	Py_XDECREF(a_mdl); Py_XDECREF(a_eul); Py_XDECREF(a_tx); Py_XDECREF(a_ty);
	Py_XDECREF(a_re);  Py_XDECREF(a_im);  Py_XDECREF(a_corr);
	Py_XDECREF(a_lo);  Py_XDECREF(a_lt);  Py_XDECREF(a_idx); Py_XDECREF(a_val);

	long n = -1;
	if (res == nullptr)
	{
		PyErr_Print();
		std::fprintf(stderr, "TTBridge: diff2_coarse_cand raised, the coarse pass goes back to the dense block\n");
		g_cand.store(nullptr, std::memory_order_release);
	}
	else
	{
		if (res != Py_None && !PyArg_ParseTuple(res, "ld", &n, best))
		{
			PyErr_Print();
			n = -1;
		}
		Py_DECREF(res);
	}
	PyGILState_Release(gil);

	if (n >= 0) { g_cand_handled.fetch_add(1); g_cand_n.fetch_add(n); } else g_cand_declined.fetch_add(1);
	return n;
}

bool diff2Fine(
		const float *mdlComplex,
		int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
		int maxR, int maxR2_padded, float padding_factor,
		int imgX, int imgY,
		const float *eulers,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag, const float *corr_img,
		const unsigned long *rot_idx, const unsigned long *trans_idx,
		float *diff2s, float sum_init,
		long orientation_num, long translation_num, long significant_num,
		long image_size, long job_num_count)
{
	t_ours_valid = false;
	if (!ensureReady() || !g_fine_usable.load(std::memory_order_acquire) || significant_num <= 0)
	{
		g_fine_declined.fetch_add(1);
		return false;
	}

	// In check mode the answer goes into a private buffer and the call declines, so RELION's own
	// kernel still writes diff2s and diff2FineCheck has two independent answers to grade.
	float *dst = diff2s;
	if (g_check)
	{
		t_ours.assign((size_t)significant_num, 0.0f);
		dst = t_ours.data();
	}

	PyGILState_STATE gil = PyGILState_Ensure();

	const long nvox = (long)mdlX * (long)mdlY * (long)mdlZ;
	const Py_ssize_t f = (Py_ssize_t)sizeof(float);
	const Py_ssize_t u = (Py_ssize_t)sizeof(unsigned long);

	PyObject *a_mdl  = PyMemoryView_FromMemory((char*)mdlComplex, nvox * 2 * f, PyBUF_READ);
	PyObject *a_eul  = PyMemoryView_FromMemory((char*)eulers,     orientation_num * 9 * f, PyBUF_READ);
	PyObject *a_tx   = PyMemoryView_FromMemory((char*)trans_x,    translation_num * f, PyBUF_READ);
	PyObject *a_ty   = PyMemoryView_FromMemory((char*)trans_y,    translation_num * f, PyBUF_READ);
	PyObject *a_re   = PyMemoryView_FromMemory((char*)Fimg_real,  image_size * f, PyBUF_READ);
	PyObject *a_im   = PyMemoryView_FromMemory((char*)Fimg_imag,  image_size * f, PyBUF_READ);
	PyObject *a_corr = PyMemoryView_FromMemory((char*)corr_img,   image_size * f, PyBUF_READ);
	PyObject *a_ri   = PyMemoryView_FromMemory((char*)rot_idx,    significant_num * u, PyBUF_READ);
	PyObject *a_ti   = PyMemoryView_FromMemory((char*)trans_idx,  significant_num * u, PyBUF_READ);
	PyObject *a_out  = PyMemoryView_FromMemory((char*)dst,        significant_num * f, PyBUF_WRITE);

	PyObject *res = nullptr;
	if (a_mdl && a_eul && a_tx && a_ty && a_re && a_im && a_corr && a_ri && a_ti && a_out)
		res = PyObject_CallFunction(g_diff2f, "OOOOOOOOOOiiiiiiifiiflllll",
				a_mdl, a_eul, a_tx, a_ty, a_re, a_im, a_corr, a_ri, a_ti, a_out,
				mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
				(double)padding_factor, imgX, imgY, (double)sum_init,
				orientation_num, translation_num, significant_num, image_size, job_num_count);

	Py_XDECREF(a_mdl); Py_XDECREF(a_eul); Py_XDECREF(a_tx); Py_XDECREF(a_ty);
	Py_XDECREF(a_re);  Py_XDECREF(a_im);  Py_XDECREF(a_corr);
	Py_XDECREF(a_ri);  Py_XDECREF(a_ti);  Py_XDECREF(a_out);

	bool handled = false;
	if (res == nullptr)
	{
		PyErr_Print();
		std::fprintf(stderr, "TTBridge: diff2_fine raised, disabling the fine device path\n");
		g_fine_usable.store(false, std::memory_order_release);
	}
	else
	{
		handled = PyObject_IsTrue(res) == 1;
		Py_DECREF(res);
	}
	PyGILState_Release(gil);

	if (g_check)
	{
		t_ours_valid = handled;
		if (handled) g_fine_handled.fetch_add(1); else g_fine_declined.fetch_add(1);
		return false;                    // let RELION compute its own answer to grade against
	}

	if (handled) g_fine_handled.fetch_add(1); else g_fine_declined.fetch_add(1);
	return handled;
}

bool wavgShells(
		const float *mdlComplex,
		int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
		int maxR, int maxR2_padded, float padding_factor,
		int imgX, int imgY,
		const float *eulers,
		const float *trans_x, const float *trans_y,
		const float *Fimg_real, const float *Fimg_imag,
		const float *weights, const float *ctfs, const int *ires,
		float *wdiff2s_parts, float *wdiff2s_XA, float *wdiff2s_AA,
		double significant_weight, double weight_norm, double part_scale, bool refs_are_ctf_corrected,
		long orientation_num, long translation_num, long image_size, long shells)
{
	static const bool on = []{ const char *e = std::getenv("TT_RELION_WAVG"); return e != nullptr && e[0] != '\0' && !(e[0] == '0' && e[1] == '\0'); }();
	static std::atomic<bool> usable{true};
	static std::atomic<PyObject*> fn{nullptr};
	if (!on || !usable.load(std::memory_order_acquire) || !ensureReady() || orientation_num <= 0)
		return false;

	PyGILState_STATE gil = PyGILState_Ensure();
	PyObject *f_wavg = fn.load(std::memory_order_acquire);
	if (f_wavg == nullptr)
	{
		PyObject *mod = PyImport_ImportModule("tt_relion.relion");
		f_wavg = mod ? PyObject_GetAttrString(mod, "wavg_shells") : nullptr;
		Py_XDECREF(mod);
		if (f_wavg == nullptr || !PyCallable_Check(f_wavg))
		{
			PyErr_Clear();
			std::fprintf(stderr, "TTBridge: tt_relion.relion.wavg_shells missing, wavg stays on the host\n");
			usable.store(false, std::memory_order_release);
			PyGILState_Release(gil);
			return false;
		}
		fn.store(f_wavg, std::memory_order_release);
	}

	const long nvox = (long)mdlX * (long)mdlY * (long)mdlZ;
	const Py_ssize_t f = (Py_ssize_t)sizeof(float);
	PyObject *a[12] = {
		PyMemoryView_FromMemory((char*)mdlComplex, nvox * 2 * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)eulers,     orientation_num * 9 * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)trans_x,    translation_num * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)trans_y,    translation_num * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)Fimg_real,  image_size * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)Fimg_imag,  image_size * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)weights,    orientation_num * translation_num * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)ctfs,       image_size * f, PyBUF_READ),
		PyMemoryView_FromMemory((char*)ires,       image_size * (Py_ssize_t)sizeof(int), PyBUF_READ),
		PyMemoryView_FromMemory((char*)wdiff2s_parts, image_size * f, PyBUF_WRITE),
		PyMemoryView_FromMemory((char*)wdiff2s_XA,    image_size * f, PyBUF_WRITE),
		PyMemoryView_FromMemory((char*)wdiff2s_AA,    image_size * f, PyBUF_WRITE)};
	bool all = true;
	for (int i = 0; i < 12; i++) all = all && a[i] != nullptr;
	PyObject *res = nullptr;
	if (all)
		res = PyObject_CallFunction(f_wavg, "OOOOOOOOOOOOiiiiiiifiidddillll",
				a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11],
				mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, maxR, maxR2_padded,
				(double)padding_factor, imgX, imgY,
				significant_weight, weight_norm, part_scale, (int)refs_are_ctf_corrected,
				orientation_num, translation_num, image_size, shells);
	for (int i = 0; i < 12; i++) Py_XDECREF(a[i]);

	bool handled = false;
	if (res == nullptr)
	{
		PyErr_Print();
		std::fprintf(stderr, "TTBridge: wavg_shells raised, wavg stays on the host\n");
		usable.store(false, std::memory_order_release);
	}
	else
	{
		handled = PyObject_IsTrue(res) == 1;
		Py_DECREF(res);
	}
	PyGILState_Release(gil);
	static std::atomic<long> n_handled{0}, n_declined{0};
	const long h = handled ? n_handled.fetch_add(1) + 1 : n_handled.load(), d = handled ? n_declined.load() : n_declined.fetch_add(1) + 1;
	if (((h + d) & 4095) == 1)
		std::fprintf(stderr, "TTBridge: wavgShells handled=%ld declined=%ld\n", h, d);
	return handled;
}

void diff2FineCheck(const float *diff2s, long significant_num)
{
	if (!g_check || !t_ours_valid || (long)t_ours.size() != significant_num)
		return;
	t_ours_valid = false;

	double mx = 0.0;
	long exact = 0;
	long bucket[10] = {0};
	for (long i = 0; i < significant_num; i++)
	{
		const double a = (double)t_ours[(size_t)i];
		const double b = (double)diff2s[i];
		if (t_ours[(size_t)i] == diff2s[i]) { exact++; continue; }
		const double den = std::fabs(b) > 0.0 ? std::fabs(b) : 1.0;
		const double r = std::fabs(a - b) / den;
		if (r > mx) mx = r;
		int k = (int)std::floor(-std::log10(r > 0.0 ? r : 1e-30));
		if (k < 0) k = 0;
		if (k > 9) k = 9;
		bucket[k]++;
	}

	std::lock_guard<std::mutex> lock(g_res_mutex);
	if (mx > g_res_max) g_res_max = mx;
	g_res_n += significant_num;
	g_res_exact += exact;
	for (int k = 0; k < 10; k++) g_res_bucket[k] += bucket[k];
	if (g_res_n - g_res_flushed >= 500000)
	{
		g_res_flushed = g_res_n;
		reportResidualLocked();
	}
}

namespace
{
	// tt_relion.relion.<name>, looked up once; NULL (and a line on stderr) when it is missing. GIL held.
	PyObject *relionFn(std::atomic<PyObject*> &slot, const char *name)
	{
		PyObject *f = slot.load(std::memory_order_acquire);
		if (f != nullptr)
			return f;
		PyObject *mod = PyImport_ImportModule("tt_relion.relion");
		f = mod ? PyObject_GetAttrString(mod, name) : nullptr;
		Py_XDECREF(mod);
		if (f == nullptr || !PyCallable_Check(f))
		{
			PyErr_Clear();
			std::fprintf(stderr, "TTBridge: tt_relion.relion.%s missing\n", name);
			return nullptr;
		}
		slot.store(f, std::memory_order_release);
		return f;
	}
}

bool splatBatch(const float *eulers, const int *wimg, const int *cnt, const int *timg, const float *tw, const float *rows,
		long O, long K, long n, int r, float padding_factor)
{
	static std::atomic<bool> usable{true};
	static std::atomic<PyObject*> fn{nullptr};
	if (O <= 0 || !usable.load(std::memory_order_acquire) || !ensureReady())
		return false;
	PyGILState_STATE gil = PyGILState_Ensure();
	PyObject *f = relionFn(fn, "splat_batch"), *res = nullptr;
	if (f != nullptr)
	{
		const Py_ssize_t image = (Py_ssize_t)(2 * r + 1) * (r + 1) * 2;
		const char *at[6] = {(const char*)eulers, (const char*)wimg, (const char*)cnt, (const char*)timg, (const char*)tw, (const char*)rows};
		const Py_ssize_t words[6] = {O * 9, O, O, K, K, n * image};
		PyObject *v[6];
		bool ok = true;
		for (int i = 0; i < 6; i++)
			ok = (v[i] = PyMemoryView_FromMemory((char*)at[i], words[i] * 4, PyBUF_READ)) != nullptr && ok;
		if (ok)
			res = PyObject_CallFunction(f, "OOOOOOlllid", v[0], v[1], v[2], v[3], v[4], v[5], O, K, n, r, (double)padding_factor);
		for (int i = 0; i < 6; i++)
			Py_XDECREF(v[i]);
		if (res == nullptr)
		{
			PyErr_Print();
			std::fprintf(stderr, "TTBridge: splat_batch raised, the back-projection stays on the host\n");
		}
	}
	if (res == nullptr)
		usable.store(false, std::memory_order_release);
	Py_XDECREF(res);
	PyGILState_Release(gil);
	return res != nullptr;
}

bool splatVolume(double *out, int Z, int Y, int X, int initZ, int initY)
{
	static std::atomic<PyObject*> fn{nullptr};
	if (!ensureReady())
		return false;
	PyGILState_STATE gil = PyGILState_Ensure();
	PyObject *f = relionFn(fn, "splat_volume"), *res = nullptr;
	if (f != nullptr)
	{
		PyObject *o = PyMemoryView_FromMemory((char*)out, (Py_ssize_t)Z * Y * X * 3 * (Py_ssize_t)sizeof(double), PyBUF_WRITE);
		if (o != nullptr)
			res = PyObject_CallFunction(f, "Oiiiii", o, Z, Y, X, initZ, initY);
		Py_XDECREF(o);
		if (res == nullptr)
			PyErr_Print();
	}
	const bool ok = res != nullptr;
	Py_XDECREF(res);
	PyGILState_Release(gil);
	return ok;
}

void report()
{
	std::fprintf(stderr, "TTBridge: diff2Coarse handled=%ld declined=%ld\n",
	             g_handled.load(), g_declined.load());
	std::fprintf(stderr, "TTBridge: diff2Fine   handled=%ld declined=%ld\n",
	             g_fine_handled.load(), g_fine_declined.load());
	if (g_cand_handled.load() + g_cand_declined.load() > 0)
		std::fprintf(stderr, "TTBridge: diff2CoarseCand handled=%ld declined=%ld candidates=%ld\n",
		             g_cand_handled.load(), g_cand_declined.load(), g_cand_n.load());
	if (g_check && g_res_n > 0)
	{
		std::lock_guard<std::mutex> lock(g_res_mutex);
		reportResidualLocked();
	}
}

}

#endif // _TT_ENABLED
