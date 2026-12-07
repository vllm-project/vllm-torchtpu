// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Zero-private-header Host row gather runtime for device-initiated channels.
//
// Each TPU rank owns at most one 4-thread NUMA-pinned worker pool that serves
// all registered 256-byte row tables in round-robin order. The device writes
// `ids = [count, row_0, ..., row_{count-1}]` and then a positive sequence
// number to `request[0]`; the worker gathers `count` 256-byte rows into
// `rows` with software prefetching and stores `sequence` (or `-sequence` on an
// out-of-bounds request, `INT32_MIN` on shutdown) to `response[0]`.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define HOST_ROW_SPIN_PAUSE() _mm_pause()
#else
#define HOST_ROW_SPIN_PAUSE() std::this_thread::yield()
#endif

namespace {

constexpr int64_t kRowBytes = 256;
constexpr int64_t kRowWords = kRowBytes / sizeof(int32_t);
constexpr size_t kWordAlign = alignof(int32_t);
constexpr size_t kHugePageBytes = 2ULL << 20;
constexpr int kThreadsPerRank = 4;
constexpr int kHelpers = kThreadsPerRank - 1;
constexpr int64_t kPrefetchDist = 28;
constexpr int32_t kStopped = INT32_MIN;
constexpr uint64_t kIdleSpinLimit = 8000000ULL;

struct StatusOrStorage {
  uint64_t rep = 0;
  void *value = nullptr;
  uint64_t pad[6]{};
};

void *LookupSymbol(void *primary, void *fallback, const char *name) {
  if (primary) {
    if (void *sym = dlsym(primary, name))
      return sym;
  }
  return fallback ? dlsym(fallback, name) : nullptr;
}

void TryPinRankThread(int rank, int sub_thread) {
  if (rank < 0 || rank >= 8 || sub_thread < 0 || sub_thread >= kThreadsPerRank)
    return;
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
    return;
  const int total = CPU_COUNT(&allowed);
  if (total < 64)
    return;
  std::vector<int> cpus;
  cpus.reserve(total);
  for (int c = 0; c < CPU_SETSIZE; ++c) {
    if (CPU_ISSET(c, &allowed))
      cpus.push_back(c);
  }
  const int phys = static_cast<int>(cpus.size()) / 2;
  const int socket_base = (rank >= 4) ? (phys / 2) : 0;
  const int local_rank = rank % 4;
  const int target = socket_base + local_rank * 6 + 2 + sub_thread;
  if (target >= 0 && target < phys) {
    cpu_set_t pin;
    CPU_ZERO(&pin);
    CPU_SET(cpus[target], &pin);
    sched_setaffinity(0, sizeof(pin), &pin);
  }
}

void GatherSlice(const int32_t *__restrict table,
                 const int32_t *__restrict row_ids,
                 int32_t *__restrict out_rows, int64_t begin, int64_t end) {
  for (int64_t i = begin; i < end; ++i) {
    const int64_t pf = i + kPrefetchDist;
    if (pf < end) {
      const int32_t *pf_ptr =
          table + static_cast<int64_t>(row_ids[pf]) * kRowWords;
      __builtin_prefetch(pf_ptr, 0, 0);
      __builtin_prefetch(pf_ptr + 16, 0, 0);
      __builtin_prefetch(pf_ptr + 32, 0, 0);
      __builtin_prefetch(pf_ptr + 48, 0, 0);
    }
    const int64_t row = row_ids[i];
    std::memcpy(out_rows + i * kRowWords, table + row * kRowWords, kRowBytes);
  }
}

struct ChannelEndpoint {
  const int32_t *table = nullptr;
  int64_t table_rows = 0;
  const int32_t *ids = nullptr;
  const int32_t *request = nullptr;
  int32_t *response = nullptr;
  int32_t *rows = nullptr;
  int64_t max_rows = 0;
  int rank = 0;
  int32_t last_seq = 0;
  std::atomic<int64_t> invalid_requests{0};
};

struct HelperProgress {
  std::atomic<uint64_t> completed_job{0};
  uint8_t pad[64 - sizeof(std::atomic<uint64_t>)]{};
};

class RankWorker {
public:
  explicit RankWorker(int rank) : rank_(rank) {
    for (int h = 0; h < kHelpers; ++h) {
      helpers_[h] = std::thread([this, h] { RunHelper(h); });
    }
    main_ = std::thread([this] { RunMain(); });
  }

  ~RankWorker() { Stop(); }

  void AddEndpoint(ChannelEndpoint *endpoint) {
    PauseGuard guard(this);
    endpoints_.push_back(endpoint);
  }

  void RemoveEndpoint(ChannelEndpoint *endpoint) {
    PauseGuard guard(this);
    auto it = std::find(endpoints_.begin(), endpoints_.end(), endpoint);
    if (it != endpoints_.end()) {
      __atomic_store_n(&endpoint->response[0], kStopped, __ATOMIC_RELEASE);
      endpoints_.erase(it);
    }
  }

  void Stop() {
    bool expected = true;
    if (!running_.compare_exchange_strong(expected, false))
      return;
    {
      std::lock_guard<std::mutex> lock(mu_);
      cv_.notify_all();
    }
    if (main_.joinable())
      main_.join();
    for (int h = 0; h < kHelpers; ++h) {
      if (helpers_[h].joinable())
        helpers_[h].join();
    }
  }

private:
  class PauseGuard {
  public:
    explicit PauseGuard(RankWorker *worker) : worker_(worker) {
      worker_->mu_.lock();
      worker_->pause_requested_.store(true, std::memory_order_release);
      worker_->cv_.notify_all();
      std::unique_lock<std::mutex> ul(worker_->mu_, std::adopt_lock);
      worker_->paused_cv_.wait(
          ul, [w = worker_] { return w->is_paused_ || !w->running_.load(); });
      ul.release();
    }

    ~PauseGuard() {
      worker_->pause_requested_.store(false, std::memory_order_release);
      worker_->cv_.notify_all();
      worker_->mu_.unlock();
    }

  private:
    RankWorker *worker_;
  };

  void RunHelper(int helper_idx) {
    const int tid = helper_idx + 1;
    TryPinRankThread(rank_, tid);
    uint64_t seen_job = 0;
    while (running_.load(std::memory_order_relaxed)) {
      const uint64_t job = job_ticket_.load(std::memory_order_acquire);
      if (job == seen_job) {
        if (sleeping_.load(std::memory_order_relaxed)) {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        } else {
          HOST_ROW_SPIN_PAUSE();
        }
        continue;
      }
      seen_job = job;
      const int64_t count = current_count_;
      const int64_t begin = (count * tid) / kThreadsPerRank;
      const int64_t end = (count * (tid + 1)) / kThreadsPerRank;
      GatherSlice(current_table_, current_ids_, current_rows_, begin, end);
      helper_progress_[helper_idx].completed_job.store(
          job, std::memory_order_release);
    }
  }

  void RunMain() {
    TryPinRankThread(rank_, 0);
    uint64_t idle_spins = 0;
    while (running_.load(std::memory_order_relaxed)) {
      if (pause_requested_.load(std::memory_order_acquire) ||
          endpoints_.empty()) {
        std::unique_lock<std::mutex> lock(mu_);
        is_paused_ = true;
        sleeping_.store(true, std::memory_order_relaxed);
        paused_cv_.notify_all();
        cv_.wait(lock, [this] {
          return !running_.load(std::memory_order_relaxed) ||
                 (!pause_requested_.load(std::memory_order_acquire) &&
                  !endpoints_.empty());
        });
        is_paused_ = false;
        idle_spins = 0;
        if (!running_.load(std::memory_order_relaxed))
          break;
      }

      bool did_work = false;
      for (ChannelEndpoint *ep : endpoints_) {
        const int32_t seq = __atomic_load_n(&ep->request[0], __ATOMIC_ACQUIRE);
        if (seq == ep->last_seq || seq <= 0)
          continue;
        ep->last_seq = seq;
        did_work = true;
        idle_spins = 0;
        if (sleeping_.load(std::memory_order_relaxed)) {
          sleeping_.store(false, std::memory_order_release);
        }

        const int64_t count = ep->ids[0];
        const int32_t *row_ids = ep->ids + 1;
        bool valid = (count >= 0 && count <= ep->max_rows);
        if (valid) {
          for (int64_t i = 0; i < count; ++i) {
            const int32_t r = row_ids[i];
            if (__builtin_expect(r < 0 || r >= ep->table_rows, 0)) {
              valid = false;
              break;
            }
          }
        }
        if (!valid) {
          ep->invalid_requests.fetch_add(1, std::memory_order_relaxed);
          __atomic_store_n(&ep->response[0], -seq, __ATOMIC_RELEASE);
          continue;
        }
        if (count == 0) {
          __atomic_store_n(&ep->response[0], seq, __ATOMIC_RELEASE);
          continue;
        }

        current_table_ = ep->table;
        current_ids_ = row_ids;
        current_rows_ = ep->rows;
        current_count_ = count;
        const uint64_t job = ++next_job_;
        job_ticket_.store(job, std::memory_order_release);

        const int64_t end0 = count / kThreadsPerRank;
        GatherSlice(ep->table, row_ids, ep->rows, 0, end0);

        for (int h = 0; h < kHelpers; ++h) {
          while (helper_progress_[h].completed_job.load(
                     std::memory_order_acquire) != job) {
            HOST_ROW_SPIN_PAUSE();
          }
        }
        __atomic_store_n(&ep->response[0], seq, __ATOMIC_RELEASE);
      }

      if (!did_work) {
        if (sleeping_.load(std::memory_order_relaxed)) {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        } else if (++idle_spins >= kIdleSpinLimit) {
          sleeping_.store(true, std::memory_order_relaxed);
        } else {
          HOST_ROW_SPIN_PAUSE();
        }
      }
    }
  }

  int rank_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable paused_cv_;
  bool is_paused_ = false;
  std::atomic<bool> pause_requested_{false};
  std::atomic<bool> sleeping_{true};
  std::atomic<bool> running_{true};
  std::vector<ChannelEndpoint *> endpoints_;

  const int32_t *current_table_ = nullptr;
  const int32_t *current_ids_ = nullptr;
  int32_t *current_rows_ = nullptr;
  int64_t current_count_ = 0;
  uint64_t next_job_ = 0;
  uint8_t ticket_pad_before_[64]{};
  std::atomic<uint64_t> job_ticket_{0};
  uint8_t ticket_pad_after_[64]{};
  HelperProgress helper_progress_[kHelpers]{};

  std::thread main_;
  std::thread helpers_[kHelpers];
};

std::mutex g_workers_mu;
std::unordered_map<int, std::unique_ptr<RankWorker>> g_workers;

RankWorker *GetOrCreateWorker(int rank) {
  std::lock_guard<std::mutex> lock(g_workers_mu);
  auto &worker = g_workers[rank];
  if (!worker)
    worker = std::make_unique<RankWorker>(rank);
  return worker.get();
}

} // namespace

extern "C" uintptr_t ExtractPinnedHostPtr(void *py_tensor_obj,
                                          const char *common_so_path,
                                          const char *xla_so_path) {
  if (!py_tensor_obj || !common_so_path || !common_so_path[0])
    return 0;

  void *common_lib =
      dlopen(common_so_path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
  if (!common_lib) {
    common_lib = dlopen(common_so_path, RTLD_NOW | RTLD_LOCAL);
  }
  if (!common_lib)
    return 0;

  void *xla_lib = nullptr;
  if (xla_so_path && xla_so_path[0]) {
    xla_lib = dlopen(xla_so_path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (!xla_lib) {
      xla_lib = dlopen(xla_so_path, RTLD_NOW | RTLD_LOCAL);
    }
  }

  using GetBaseTensorBufferFn = void (*)(void *, const void *);
  using AwaitBufferFn = void (*)(void *, void *);
  using DestroyHandleFn = void (*)(void *);
  using AcquireExternalRefFn = void (*)(void *, void *);
  using DeletingDtorFn = void (*)(void *);

  auto get_base = reinterpret_cast<GetBaseTensorBufferFn>(
      LookupSymbol(common_lib, xla_lib,
                   "_ZN9torch_tpu19GetBaseTensorBufferERKN2at6TensorE"));
  auto await_buf = reinterpret_cast<AwaitBufferFn>(LookupSymbol(
      common_lib, xla_lib, "_ZN9torch_tpu18TensorBufferHandle11AwaitBufferEv"));
  auto destroy_handle = reinterpret_cast<DestroyHandleFn>(LookupSymbol(
      common_lib, xla_lib, "_ZN9torch_tpu18TensorBufferHandleD1Ev"));
  auto acquire_ref = reinterpret_cast<AcquireExternalRefFn>(
      LookupSymbol(xla_lib, common_lib,
                   "_ZN3xla14PjRtCApiBuffer24AcquireExternalReferenceEv"));
  if (!get_base || !await_buf || !destroy_handle || !acquire_ref)
    return 0;

  // CPython 64-bit THPVariable layout: PyObject_HEAD (2 pointers) + at::Tensor.
  const void *at_tensor =
      reinterpret_cast<const char *>(py_tensor_obj) + 2 * sizeof(void *);

  StatusOrStorage handle_so;
  get_base(&handle_so, at_tensor);
  if (handle_so.rep != 1)
    return 0;

  StatusOrStorage buf_so;
  await_buf(&buf_so, &handle_so.value);
  if (buf_so.rep != 1 || !buf_so.value) {
    destroy_handle(&handle_so.value);
    return 0;
  }

  StatusOrStorage ref_so;
  acquire_ref(&ref_so, buf_so.value);
  uintptr_t ptr = 0;
  if (ref_so.rep == 1 && ref_so.value) {
    // PjRtCApiExternalReference: offset 0 = vtable, offset 8 = void* data_ptr_.
    ptr = reinterpret_cast<const uintptr_t *>(ref_so.value)[1];
    auto vtable = *reinterpret_cast<void ***>(ref_so.value);
    reinterpret_cast<DeletingDtorFn>(vtable[1])(ref_so.value);
  }
  destroy_handle(&handle_so.value);
  return ptr;
}

extern "C" void WritePinnedHostWord(uintptr_t ptr, int32_t value) {
  if (ptr && (ptr % kWordAlign) == 0) {
    __atomic_store_n(reinterpret_cast<int32_t *>(ptr), value, __ATOMIC_RELEASE);
  }
}

extern "C" int AdviseHostRowHugePages(void *data, size_t size_bytes) {
  if (!data || size_bytes < kHugePageBytes)
    return 0;
  const uintptr_t raw = reinterpret_cast<uintptr_t>(data);
  const uintptr_t aligned_begin =
      (raw + kHugePageBytes - 1) & ~(kHugePageBytes - 1);
  const uintptr_t aligned_end = (raw + size_bytes) & ~(kHugePageBytes - 1);
  if (aligned_end <= aligned_begin)
    return 0;
#ifdef MADV_HUGEPAGE
  return madvise(reinterpret_cast<void *>(aligned_begin),
                 aligned_end - aligned_begin, MADV_HUGEPAGE);
#else
  return 0;
#endif
}

extern "C" ChannelEndpoint *RegisterHostRowChannelPtrs(
    const void *table, int64_t table_rows, uintptr_t ids_ptr, uintptr_t req_ptr,
    uintptr_t resp_ptr, uintptr_t rows_ptr, int64_t max_rows, int rank) {
  if (!table || table_rows <= 0 || max_rows <= 0)
    return nullptr;
  const uintptr_t pages[4] = {ids_ptr, req_ptr, resp_ptr, rows_ptr};
  for (uintptr_t p : pages) {
    if (!p || (p % kWordAlign) != 0)
      return nullptr;
  }
  auto *ep = new ChannelEndpoint();
  ep->table = static_cast<const int32_t *>(table);
  ep->table_rows = table_rows;
  ep->ids = reinterpret_cast<const int32_t *>(ids_ptr);
  ep->request = reinterpret_cast<const int32_t *>(req_ptr);
  ep->response = reinterpret_cast<int32_t *>(resp_ptr);
  ep->rows = reinterpret_cast<int32_t *>(rows_ptr);
  ep->max_rows = max_rows;
  ep->rank = rank;
  __atomic_store_n(&ep->response[0], 0, __ATOMIC_RELEASE);
  GetOrCreateWorker(rank)->AddEndpoint(ep);
  return ep;
}

extern "C" void UnregisterHostRowChannel(ChannelEndpoint *ep) {
  if (!ep)
    return;
  RankWorker *worker = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_workers_mu);
    auto it = g_workers.find(ep->rank);
    if (it != g_workers.end())
      worker = it->second.get();
  }
  if (worker)
    worker->RemoveEndpoint(ep);
  delete ep;
}

extern "C" int64_t HostRowChannelInvalidCount(const ChannelEndpoint *ep) {
  return ep ? ep->invalid_requests.load(std::memory_order_relaxed) : 0;
}

extern "C" void PublishHostRowRequest(int32_t *req_ptr, int32_t sequence) {
  __atomic_store_n(req_ptr, sequence, __ATOMIC_RELEASE);
}

extern "C" int32_t ReadHostRowResponse(const int32_t *resp_ptr) {
  return __atomic_load_n(resp_ptr, __ATOMIC_ACQUIRE);
}

extern "C" void StopAllHostRowWorkers() {
  std::unordered_map<int, std::unique_ptr<RankWorker>> workers;
  {
    std::lock_guard<std::mutex> lock(g_workers_mu);
    workers.swap(g_workers);
  }
  for (auto &[_, worker] : workers) {
    worker->Stop();
  }
}
