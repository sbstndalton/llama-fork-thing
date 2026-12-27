// SPDX-License-Identifier: MIT
#pragma once
#include "mflashkv_batch.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ggml_ssd::kv {

struct SlabConfig {
    std::string path;
    uint64_t total_blocks = 0;
    bool direct_io = true;
    bool allow_buffered_fallback = true;
    bool prefer_io_uring = true;
    uint32_t max_coalesce_blocks = kMaxCoalesceBlocks;
    uint32_t wrr_high_weight = 16;
    uint32_t wrr_low_weight = 1;
    // Free-space safety margin beyond target slab size (F12); 0 disables statvfs check for unit tests on small tmpfs
    uint64_t min_free_margin_bytes = 64ULL * 1024ULL * 1024ULL;
    // Enforce exclusive non-blocking flock in parent dir (F8)
    bool require_exclusive_lock = true;
};

struct WaveHandle {
    uint64_t id = 0;
    bool valid() const noexcept { return id != 0; }
};

// Secure directory & file helpers shared by slab and catalog (T2-S23 F3, LOW 2):
// Opens directory with O_DIRECTORY|O_NOFOLLOW. If created by this call, sets 0700.
// If the directory already exists, refuses it (-EACCES / -EPERM) if owner != geteuid()
// or mode != 0700, without modifying permissions of an arbitrary existing directory.
int open_dir_secure(const std::string & dir_path, bool create_if_missing, int & out_dfd);
// Split "/a/b/file" -> ("/a/b", "file"); returns false if basename is empty, "." or "..".
bool split_parent_basename(const std::string & full_path, std::string & out_dir, std::string & out_base);

class MFlashKvSlab {
public:
    MFlashKvSlab();
    ~MFlashKvSlab();

    MFlashKvSlab(const MFlashKvSlab &) = delete;
    MFlashKvSlab & operator=(const MFlashKvSlab &) = delete;

    int open(const SlabConfig & cfg);
    void close();

    // Truncate slab to 0 and re-truncate to total_blocks (F4 purge / wipe).
    int purge_and_retruncate();

    // Reclaim/zero a freed block range on disk (F4 TTL & prefix erasure):
    // uses FALLOC_FL_PUNCH_HOLE|FALLOC_FL_KEEP_SIZE on Linux with aligned-zero pwrite fallback.
    int punch_hole(uint64_t start_block, uint64_t num_blocks);

    WaveHandle submit_batch(const IoBatch & batch);
    int finish_batch(WaveHandle handle);

    SlabStats stats() const;
    uint64_t total_blocks() const noexcept { return cfg_.total_blocks; }
    bool is_open() const noexcept { return fd_ >= 0; }
    int dir_fd() const noexcept { return dir_fd_; }

private:
    struct CoalescedExtent {
        uint64_t start_block = 0;
        uint32_t num_blocks = 0;
        uint8_t * address = nullptr;
        uint32_t result_begin = 0;
    };

    struct PendingJob {
        uint64_t id = 0;
        IoOp op = IoOp::Read;
        IoPriority priority = IoPriority::HighRead;
        uint32_t item_count = 0;
        IoStatus * results = nullptr;
        std::vector<CoalescedExtent> extents;
        std::mutex job_mtx;
        std::condition_variable job_cv;
        bool done = false;
        int status_rc = 0;
    };

    void worker_loop();
    int execute_extents(PendingJob & job);
    int execute_extents_posix(PendingJob & job);
    bool reopen_buffered_locked();

#ifdef __linux__
    struct UringState;
    int init_uring();
    void close_uring();
    int execute_extents_uring(PendingJob & job);
    std::unique_ptr<UringState> uring_;
#endif

    SlabConfig cfg_;
    std::string slab_basename_;
    int dir_fd_ = -1;
    int lock_fd_ = -1;
    int fd_ = -1;
    bool using_io_uring_ = false;
    bool using_direct_io_ = false;

    mutable std::mutex mtx_;
    std::condition_variable worker_cv_;
    bool stop_ = false;
    std::thread worker_;
    uint64_t next_job_id_ = 1;
    uint32_t high_budget_ = 16;

    std::deque<std::shared_ptr<PendingJob>> high_q_;
    std::deque<std::shared_ptr<PendingJob>> low_q_;
    std::unordered_map<uint64_t, std::shared_ptr<PendingJob>> jobs_;

    SlabStats stats_{};
};

} // namespace ggml_ssd::kv
