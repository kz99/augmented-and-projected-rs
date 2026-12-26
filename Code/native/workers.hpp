#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace pcs_workers {
// Matches NativeSettings in src/execution.rs. Each submitted job inherits
// the caller's settings. The Rust guard restores them at the end of a call.
struct Settings {
  uint32_t workers = 1, fft_tile = 65536, window_tile = 65536, tree_block = 0;
  uint32_t split_rs = 0, batch_orbit = 0, fast_scales = 0, compare_orbit = 0;
};
inline thread_local Settings settings{};
inline thread_local unsigned dispatches = 0;
inline thread_local unsigned peak_workers = 1;
inline int limit() { return int(settings.workers); }
inline thread_local bool inside = false;

// The calling thread executes slot zero. Nested work stays on its current slot.
class Pool {
  std::mutex submission, mutex;
  std::condition_variable start, finished;
  std::function<void(int)> job;
  std::vector<std::thread> threads;
  int generation = 0, active = 0, pending = 0;
  bool stop = false;
  Settings job_settings;

public:
  Pool() {
    for (int id = 1; id < 8; ++id)
      threads.emplace_back([this, id] {
        inside = true;
        int seen = 0;
        std::unique_lock lock(mutex);
        for (;;) {
          start.wait(lock, [&] { return stop || generation != seen; });
          if (stop)
            return;
          seen = generation;
          if (id >= active)
            continue;
          settings = job_settings;
          lock.unlock();
          job(id);
          lock.lock();
          if (--pending == 0)
            finished.notify_one();
        }
      });
  }
  ~Pool() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    start.notify_all();
    for (auto &thread : threads)
      thread.join();
  }
  void run(int count, const std::function<void(int)> &fn) {
    std::lock_guard submit(submission);
    ++dispatches;
    {
      std::lock_guard lock(mutex);
      active = count;
      pending = count - 1;
      job_settings = settings;
      job = fn;
      ++generation;
    }
    start.notify_all();
    inside = true;
    fn(0);
    inside = false;
    std::unique_lock lock(mutex);
    finished.wait(lock, [&] { return pending == 0; });
    job = {};
    peak_workers = std::max(peak_workers, unsigned(count));
  }
};
inline Pool &pool() {
  static Pool p;
  return p;
}
template <class F> void ranges(size_t count, size_t grain, F f) {
  if (count == 0)
    return;
  const int workers = int(std::min<size_t>(limit(), (count + grain - 1) / grain));
  if (workers <= 1 || inside) {
    f(0, count);
    return;
  }
  pool().run(workers, [&](int id) { f(count * id / workers, count * (id + 1) / workers); });
}

// Give each worker one job, then dispatch independent subtrees to the
// next available worker. Nested calls run sequentially on the caller.
template <class F> void jobs(size_t count, F f) {
  const size_t runners = std::min<size_t>(limit(), count);
  if (runners <= 1 || inside) {
    for (size_t job = 0; job < count; ++job)
      f(job);
    return;
  }
  std::atomic<size_t> next{runners};
  ranges(runners, 1, [&](size_t first, size_t end) {
    for (size_t id = first; id < end; ++id)
      for (size_t job = id; job < count; job = next.fetch_add(1, std::memory_order_relaxed))
        f(job);
  });
}
} // namespace pcs_workers

