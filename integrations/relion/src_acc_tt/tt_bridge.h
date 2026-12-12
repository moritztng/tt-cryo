// SPDX-License-Identifier: GPL-2.0-only

#ifndef ACC_TT_BRIDGE_H_
#define ACC_TT_BRIDGE_H_

#include <algorithm>

// Tenstorrent backend bridge. The ONLY file in RELION that knows about Python.
//
// The interface is deliberately plain C++ over plain arrays so that replacing the embedded-CPython
// implementation with a C++ libttnn one later needs no change anywhere else in RELION. Every entry
// point returns bool: false means "declined, use your own kernel", so an unsupported shape or a
// broken device degrades to the existing CPU path instead of failing the run.

namespace TTBridge
{
	// Coarse squared-difference kernel, 3D reference and 2D data.
	// mdlComplex is the padded Fourier reference, interleaved (re,im) per voxel.
	// diff2s is [orientation_num][translation_num], inner stride translation_num, ACCUMULATED onto.
	bool diff2Coarse(
			const float *mdlComplex,
			int mdlX, int mdlY, int mdlZ, int mdlInitY, int mdlInitZ,
			int maxR, int maxR2_padded, float padding_factor,
			int imgX, int imgY,
			const float *eulers,
			const float *trans_x, const float *trans_y,
			const float *Fimg_real, const float *Fimg_imag, const float *corr_img,
			float *diff2s,
			long orientation_num, long translation_num, long image_size);

	// Whether the coarse pass can come back in candidate form (TT_RELION_CAND_WINDOW > 0 and the entry exists).
	bool candOn();

	// Candidate window width from TT_RELION_CAND_WINDOW (0 when unset/disabled).
	double candWindow();

	// Multi-class 2D coarse squared-difference kernel (Class2D, mdlZ == 0).
	// Scores one particle against nr_classes 2D references in a single batched call.
	// mdlComplexes[k] is class k's padded 2D Fourier reference [mdlX * mdlY * 2].
	// eulers[k] has orientation_nums[k] * 9 floats.
	// diff2s_out is [sum(orientation_nums), translation_num], OVERWRITTEN.
	// Returns false when declined (caller falls back to per-class diff2Coarse / diff2CoarseCand).
	bool diff2CoarseMulti2D(
			const float *const *mdlComplexes, long nr_classes,
			int mdlX, int mdlY, int mdlInitY,
			int maxR, int maxR2_padded, float padding_factor,
			int imgX, int imgY,
			const float *const *eulers, const long *orientation_nums,
			const float *trans_x, const float *trans_y,
			const float *Fimg_real, const float *Fimg_imag, const float *corr_img,
			float *diff2s_out,
			long translation_num, long image_size);

	// The coarse pass in candidate form. lo [orientation_num] and lt [translation_num] are -log priors of the
	// orientations and translations (inf = excluded). On success fills idx (orientation * translation_num +
	// translation, ascending) and val (diff2 + lo + lt minus the particle's minimum of it) for every sample
	// within the window of that minimum, sets *best to the minimum and returns the count. A sample left out
	// weighs under exp(-window) of the best one. Returns -1 when declined (off, over cap, a failure): the
	// caller then runs the dense pass.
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
			long orientation_num, long translation_num, long image_size);

	// Fine squared-difference kernel, 3D reference and 2D data. Same computation as the coarse
	// pass over a different, data-dependent orientation set; RELION asks for significant_num
	// entries of the orientation x translation matrix, named by rot_idx/trans_idx, and adds
	// sum_init to each. diff2s is [significant_num] and is ACCUMULATED onto.
	//
	// job_idx/job_num are RELION's CUDA block geometry and are deliberately not taken: the jobs
	// tile [0, significant_num) in order, so rot_idx/trans_idx already name every entry exactly
	// once (makeJobsForDiff2Fine, src/acc/acc_helper_functions_impl.h).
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
			long image_size, long job_num_count);

	// TT_RELION_CHECK=1 only. diff2Fine then computes into a private buffer and returns false, so
	// RELION runs its own kernel; this is called once RELION's kernel has written diff2s and
	// grades one against the other. Returns immediately when the mode is off.
	void diff2FineCheck(const float *diff2s, long significant_num);

	// Resident E-step, one call per particle batch from MlOptimiser::expectationSomeParticles.
	// The chips hold the particles and this iteration's reference; the call names particles and
	// their sampling. For every particle it covers it fills sig_off[p]..sig_off[p+1] of sig_idx
	// (flat RELION Mweight index, [class][dir][psi][trans]) and sig_d2, plus min_d2[p], and sets
	// covered[p] = 1. Entries absent from the set are insignificant. covered[p] = 0 means RELION
	// runs its own pass 0 for that particle. Returns false when no particle was covered.
	bool estepBatch(
			const long *part_ids, long nr_parts,
			const int *dir_lo, const int *dir_hi, const int *psi_lo, const int *psi_hi,
			long nr_trans, int iter,
			long *sig_off, unsigned long *sig_idx, float *sig_d2, long sig_cap,
			float *min_d2, unsigned char *covered);

	// The wavg kernel of storeWeightedSums, 3D reference and 2D data, for one particle (TT_RELION_WAVG=1). RELION
	// folds the three per-pixel outputs into resolution shells and keeps nothing else of them, so the chip returns
	// shell sums; they come back in the per-pixel arrays (a shell's sum on its first pixel, the rounding of that
	// float on its second, zero elsewhere), so the caller's fold over ires is unchanged. weights is
	// [orientation_num][translation_num] with the samples that were never scored at the lowest float; ires is the
	// shell of each pixel (-1: none). All three outputs are OVERWRITTEN (the caller's are zero before the kernel).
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
			long orientation_num, long translation_num, long image_size, long shells);

	// The back-projection on the chips (TT_RELION_SPLAT_CHIP, tt_relion/splat.py). splatBatch: O orientations with K
	// terms over n images into the volume a chip of this rank keeps; eulers [O][9] RELION's matrices, wimg [O] each
	// orientation's weight image, cnt [O] its number of terms, timg / tw [K] a term's shifted image and weight (<= 1),
	// rows [n][2 r + 1][r + 1][2] the images (row y + r, pixel x; a weight image is zero where RELION splats nothing).
	// False: nothing was taken and the caller splats on the host. splatVolume: adds the chips' volumes to out, double
	// [Z][Y][X][3] (voxel (x, y, z) at [z - initZ][y - initY][x]); the chips start again from zero. False on failure:
	// the run must stop, the batches are on the chips only.
	bool splatBatch(const float *eulers, const int *wimg, const int *cnt, const int *timg, const float *tw, const float *rows,
			long O, long K, long n, int r, float padding_factor);
	bool splatVolume(double *out, int Z, int Y, int X, int initZ, int initY);
	bool splatVolume(float *out, int Z, int Y, int X, int initZ, int initY);

	// Diagnostics: how many calls were handled on device and how many declined.
	void report();

	// Eagerly initialize Python and asynchronously spawn device_server subprocess(es)
	// in a background thread so boot overlaps with RELION's pre-iteration CPU setup.
	// nr_threads (>0): RELION's --j thread count, used to cap Q.batch so a rank's
	// batch size never exceeds the maximum simultaneous particles it can submit.
	void prewarm(int nr_threads = 0);
}

#endif /* ACC_TT_BRIDGE_H_ */
