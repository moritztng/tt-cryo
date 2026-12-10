#ifndef TT_ASYNC_BACKPROJ_H_
#define TT_ASYNC_BACKPROJ_H_

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "src/acc/acc_backprojector.h"
#include "src/acc/acc_projector.h"
#include "src/acc/acc_helper_functions.h"

namespace TTAsyncBP {

struct Job {
	AccBackprojector *bp;
	AccProjectorKernel projector;
	std::vector<XFLOAT> img_real;
	std::vector<XFLOAT> img_imag;
	std::vector<XFLOAT> trans_x;
	std::vector<XFLOAT> trans_y;
	std::vector<XFLOAT> trans_z;
	std::vector<XFLOAT> weights;
	std::vector<XFLOAT> minvsigma2s;
	std::vector<XFLOAT> ctfs;
	std::vector<XFLOAT> eulers;
	unsigned long translation_num;
	XFLOAT significant_weight;
	XFLOAT weight_norm;
	int imgX, imgY, imgZ;
	unsigned long orientation_num;
	bool data_is_3D;
	bool do_grad;
	bool ctf_premultiplied;
};

class Pool {
public:
	static Pool &instance() {
		static Pool p;
		return p;
	}

	bool enabled() const { return enabled_; }

	void submit(Job &&job) {
		ensure_started();
		std::unique_lock<std::mutex> lk(mu_);
		cv_space_.wait(lk, [&] { return q_.size() < max_q_; });
		q_.push_back(std::move(job));
		++in_flight_;
		lk.unlock();
		cv_work_.notify_one();
	}

	void drain() {
		if (!started_) return;
		std::unique_lock<std::mutex> lk(mu_);
		cv_done_.wait(lk, [&] { return in_flight_ == 0; });
	}

private:
	Pool() {
		const char *env = std::getenv("TT_RELION_ASYNC_BP");
		enabled_ = (env == nullptr || std::atoi(env) != 0);
		const char *tenv = std::getenv("TT_RELION_ASYNC_BP_THREADS");
		int hc = (int)std::thread::hardware_concurrency();
		if (tenv && std::atoi(tenv) > 0) n_threads_ = std::atoi(tenv);
		else n_threads_ = std::max(2, std::min(6, hc / 4));
		max_q_ = (size_t)n_threads_ * 16;
	}

	~Pool() {
		if (!started_) return;
		{
			std::lock_guard<std::mutex> lk(mu_);
			stop_ = true;
		}
		cv_work_.notify_all();
		for (auto &t : workers_) {
			if (t.joinable()) t.join();
		}
	}

	void ensure_started() {
		if (started_.load(std::memory_order_acquire)) return;
		std::lock_guard<std::mutex> lk(mu_);
		if (started_.load(std::memory_order_relaxed)) return;
		for (int i = 0; i < n_threads_; ++i) {
			workers_.emplace_back([this] { worker_loop(); });
		}
		started_.store(true, std::memory_order_release);
	}

	void worker_loop() {
		for (;;) {
			Job j;
			{
				std::unique_lock<std::mutex> lk(mu_);
				cv_work_.wait(lk, [&] { return stop_ || !q_.empty(); });
				if (stop_ && q_.empty()) return;
				j = std::move(q_.front());
				q_.pop_front();
				cv_space_.notify_one();
			}
			runBackProjectKernel(
				*j.bp,
				j.projector,
				j.img_real.data(),
				j.img_imag.data(),
				j.trans_x.data(),
				j.trans_y.data(),
				j.trans_z.empty() ? nullptr : j.trans_z.data(),
				j.weights.data(),
				j.minvsigma2s.empty() ? nullptr : j.minvsigma2s.data(),
				j.ctfs.data(),
				j.translation_num,
				j.significant_weight,
				j.weight_norm,
				j.eulers.data(),
				j.imgX,
				j.imgY,
				j.imgZ,
				j.orientation_num,
				j.data_is_3D,
				j.do_grad,
				j.ctf_premultiplied,
				0);
			{
				std::lock_guard<std::mutex> lk(mu_);
				if (--in_flight_ == 0) cv_done_.notify_all();
			}
		}
	}

	bool enabled_ = true;
	int n_threads_ = 4;
	size_t max_q_ = 64;
	std::atomic<bool> started_{false};
	bool stop_ = false;
	size_t in_flight_ = 0;
	std::mutex mu_;
	std::condition_variable cv_work_;
	std::condition_variable cv_space_;
	std::condition_variable cv_done_;
	std::deque<Job> q_;
	std::vector<std::thread> workers_;
};

inline bool submit_backproject(
		AccBackprojector &BP,
		AccProjectorKernel &projector,
		XFLOAT *d_img_real,
		XFLOAT *d_img_imag,
		XFLOAT *trans_x,
		XFLOAT *trans_y,
		XFLOAT *trans_z,
		XFLOAT *d_weights,
		XFLOAT *d_Minvsigma2s,
		XFLOAT *d_ctfs,
		unsigned long translation_num,
		XFLOAT significant_weight,
		XFLOAT weight_norm,
		XFLOAT *d_eulers,
		int imgX, int imgY, int imgZ,
		unsigned long orientation_num,
		bool data_is_3D,
		bool do_grad,
		bool ctf_premultiplied) {
	Pool &pool = Pool::instance();
	if (!pool.enabled() || orientation_num == 0 || translation_num == 0) return false;
	const size_t n_img = (size_t)imgX * (size_t)imgY * (size_t)(data_is_3D ? imgZ : 1);
	const size_t n_w = (size_t)orientation_num * (size_t)translation_num;
	Job j;
	j.bp = &BP;
	j.projector = projector;
	j.img_real.assign(d_img_real, d_img_real + n_img);
	j.img_imag.assign(d_img_imag, d_img_imag + n_img);
	j.trans_x.assign(trans_x, trans_x + translation_num);
	j.trans_y.assign(trans_y, trans_y + translation_num);
	if (trans_z != nullptr) j.trans_z.assign(trans_z, trans_z + translation_num);
	j.weights.assign(d_weights, d_weights + n_w);
	if (d_Minvsigma2s != nullptr) j.minvsigma2s.assign(d_Minvsigma2s, d_Minvsigma2s + n_img);
	j.ctfs.assign(d_ctfs, d_ctfs + n_img);
	j.eulers.assign(d_eulers, d_eulers + (size_t)orientation_num * 9);
	j.translation_num = translation_num;
	j.significant_weight = significant_weight;
	j.weight_norm = weight_norm;
	j.imgX = imgX;
	j.imgY = imgY;
	j.imgZ = imgZ;
	j.orientation_num = orientation_num;
	j.data_is_3D = data_is_3D;
	j.do_grad = do_grad;
	j.ctf_premultiplied = ctf_premultiplied;
	pool.submit(std::move(j));
	return true;
}

inline void drain() {
	Pool::instance().drain();
}

}  // namespace TTAsyncBP

#endif  // TT_ASYNC_BACKPROJ_H_
