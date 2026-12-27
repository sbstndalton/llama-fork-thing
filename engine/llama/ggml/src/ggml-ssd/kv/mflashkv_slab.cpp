// SPDX-License-Identifier: MIT
#include "mflashkv_slab.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/falloc.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif

namespace ggml_ssd::kv {

#ifdef __linux__
struct MFlashKvSlab::UringState {
    int ring_fd = -1;
    void * sq = MAP_FAILED;
    void * cq = MAP_FAILED;
    io_uring_sqe * sqes = static_cast<io_uring_sqe *>(MAP_FAILED);
    size_t sq_size = 0;
    size_t cq_size = 0;
    size_t sqes_size = 0;
    unsigned * sq_head = nullptr;
    unsigned * sq_tail = nullptr;
    unsigned * sq_mask = nullptr;
    unsigned * sq_array = nullptr;
    unsigned * cq_head = nullptr;
    unsigned * cq_tail = nullptr;
    unsigned * cq_mask = nullptr;
    io_uring_cqe * cqes = nullptr;
    unsigned sq_entries = 0;
};
#endif

bool split_parent_basename(const std::string & full_path, std::string & out_dir, std::string & out_base) {
    if (full_path.empty()) return false;
    const size_t pos = full_path.find_last_of('/');
    if (pos == std::string::npos) {
        out_dir = ".";
        out_base = full_path;
    } else if (pos == 0) {
        out_dir = "/";
        out_base = full_path.substr(1);
    } else {
        out_dir = full_path.substr(0, pos);
        out_base = full_path.substr(pos + 1);
    }
    if (out_base.empty() || out_base == "." || out_base == ".." || out_base.find('/') != std::string::npos) {
        return false;
    }
    return true;
}

int open_dir_secure(const std::string & dir_path, bool create_if_missing, int & out_dfd) {
    out_dfd = -1;
    if (dir_path.empty()) return -EINVAL;

    bool created = false;
    if (create_if_missing) {
        if (::mkdir(dir_path.c_str(), 0700) == 0) {
            created = true;
        } else if (errno != EEXIST) {
            return -errno;
        }
    }

    int dfd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) {
        return -errno;
    }

    struct stat st{};
    if (::fstat(dfd, &st) != 0) {
        int err = -errno;
        ::close(dfd);
        return err;
    }
    if (!S_ISDIR(st.st_mode)) {
        ::close(dfd);
        return -ENOTDIR;
    }
    const uid_t me = ::geteuid();
    if (me != 0 && st.st_uid != me) {
        ::close(dfd);
        return -EPERM;
    }
    // LOW 2: Only chmod a directory we just created; refuse arbitrary existing dirs with wrong mode!
    if ((st.st_mode & 0777) != 0700) {
        if (!created) {
            ::close(dfd);
            return -EACCES;
        }
        if (::fchmod(dfd, 0700) != 0) {
            int err = -errno;
            ::close(dfd);
            return err;
        }
    }
    out_dfd = dfd;
    return 0;
}

namespace {

int pread_exact(int fd, uint8_t * dst, size_t nbytes, off_t off) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, dst + done, nbytes - done, off + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO;
        done += static_cast<size_t>(r);
    }
    return 0;
}

int pwrite_exact(int fd, const uint8_t * src, size_t nbytes, off_t off) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = ::pwrite(fd, src + done, nbytes - done, off + static_cast<off_t>(done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (w == 0) return -EIO;
        done += static_cast<size_t>(w);
    }
    return 0;
}

int open_reg_nofollow(int dfd, const char * base, int extra_flags) {
    int fd = ::openat(dfd, base, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | extra_flags, 0600);
    if (fd < 0) {
        return -errno;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        int err = -errno;
        ::close(fd);
        return err;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        return -EINVAL;
    }
    const uid_t me = ::geteuid();
    if (me != 0 && st.st_uid != me) {
        ::close(fd);
        return -EPERM;
    }
    if ((st.st_mode & 0777) != 0600) {
        (void) ::fchmod(fd, 0600);
    }
    return fd;
}

} // namespace

MFlashKvSlab::MFlashKvSlab() = default;

MFlashKvSlab::~MFlashKvSlab() {
    close();
}

#ifdef __linux__
int MFlashKvSlab::init_uring() {
    uring_ = std::make_unique<UringState>();
    io_uring_params p{};
    int fd = static_cast<int>(::syscall(__NR_io_uring_setup, kMaxWaveDepth, &p));
    if (fd < 0) {
        int err = -errno;
        uring_.reset();
        return err;
    }
    uring_->ring_fd = fd;
    uring_->sq_size = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    uring_->cq_size = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        uring_->sq_size = uring_->cq_size = std::max(uring_->sq_size, uring_->cq_size);
    }
    uring_->sq = ::mmap(nullptr, uring_->sq_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, IORING_OFF_SQ_RING);
    if (uring_->sq == MAP_FAILED) {
        int err = -errno;
        close_uring();
        return err;
    }
    uring_->cq = (p.features & IORING_FEAT_SINGLE_MMAP)
                     ? uring_->sq
                     : ::mmap(nullptr, uring_->cq_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, IORING_OFF_CQ_RING);
    if (uring_->cq == MAP_FAILED) {
        int err = -errno;
        close_uring();
        return err;
    }
    uring_->sqes_size = p.sq_entries * sizeof(io_uring_sqe);
    uring_->sqes = static_cast<io_uring_sqe *>(
        ::mmap(nullptr, uring_->sqes_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, IORING_OFF_SQES));
    if (uring_->sqes == MAP_FAILED) {
        int err = -errno;
        close_uring();
        return err;
    }
    auto sq_ptr = [this](unsigned off) {
        return reinterpret_cast<unsigned *>(static_cast<char *>(uring_->sq) + off);
    };
    auto cq_ptr = [this](unsigned off) {
        return reinterpret_cast<unsigned *>(static_cast<char *>(uring_->cq) + off);
    };
    uring_->sq_head = sq_ptr(p.sq_off.head);
    uring_->sq_tail = sq_ptr(p.sq_off.tail);
    uring_->sq_mask = sq_ptr(p.sq_off.ring_mask);
    uring_->sq_array = sq_ptr(p.sq_off.array);
    uring_->cq_head = cq_ptr(p.cq_off.head);
    uring_->cq_tail = cq_ptr(p.cq_off.tail);
    uring_->cq_mask = cq_ptr(p.cq_off.ring_mask);
    uring_->cqes = reinterpret_cast<io_uring_cqe *>(static_cast<char *>(uring_->cq) + p.cq_off.cqes);
    uring_->sq_entries = p.sq_entries;
    return 0;
}

void MFlashKvSlab::close_uring() {
    if (!uring_) return;
    if (uring_->sqes != MAP_FAILED) ::munmap(uring_->sqes, uring_->sqes_size);
    if (uring_->cq != MAP_FAILED && uring_->cq != uring_->sq) ::munmap(uring_->cq, uring_->cq_size);
    if (uring_->sq != MAP_FAILED) ::munmap(uring_->sq, uring_->sq_size);
    if (uring_->ring_fd >= 0) ::close(uring_->ring_fd);
    uring_.reset();
}

int MFlashKvSlab::execute_extents_uring(PendingJob & job) {
    if (!uring_) return execute_extents_posix(job);

    int overall_rc = 0;
    const size_t total_ext = job.extents.size();
    const unsigned wave_cap = std::max(1u, std::min(uring_->sq_entries, kMaxWaveDepth));

    for (size_t base = 0; base < total_ext; base += wave_cap) {
        const size_t wave_n = std::min(static_cast<size_t>(wave_cap), total_ext - base);
        unsigned tail = __atomic_load_n(uring_->sq_tail, __ATOMIC_RELAXED);
        const unsigned mask = *uring_->sq_mask;
        for (size_t k = 0; k < wave_n; ++k) {
            const auto & ext = job.extents[base + k];
            const unsigned idx = tail & mask;
            io_uring_sqe & sqe = uring_->sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = (job.op == IoOp::Read) ? IORING_OP_READ : IORING_OP_WRITE;
            sqe.fd = fd_;
            sqe.off = ext.start_block * static_cast<uint64_t>(kBlockBytes);
            sqe.addr = reinterpret_cast<uint64_t>(ext.address);
            sqe.len = ext.num_blocks * kBlockBytes;
            sqe.user_data = static_cast<uint64_t>(base + k);
            uring_->sq_array[idx] = idx;
            ++tail;
        }
        __atomic_store_n(uring_->sq_tail, tail, __ATOMIC_RELEASE);

        unsigned to_submit = static_cast<unsigned>(wave_n);
        unsigned completed = 0;
        while (completed < wave_n) {
            const unsigned min_complete = static_cast<unsigned>(wave_n - completed);
            int enter_rc = static_cast<int>(::syscall(
                __NR_io_uring_enter, uring_->ring_fd, to_submit, min_complete, IORING_ENTER_GETEVENTS, nullptr, 0));
            if (enter_rc < 0) {
                if (errno == EINTR) continue;
                int err = -errno;
                for (size_t k = 0; k < wave_n; ++k) {
                    const auto & ext = job.extents[base + k];
                    for (uint32_t j = 0; j < ext.num_blocks; ++j) {
                        if (job.results[ext.result_begin + j].code == IoCode::Pending) {
                            job.results[ext.result_begin + j].code = IoCode::IoError;
                            job.results[ext.result_begin + j].sys_errno = -err;
                        }
                    }
                }
                return err;
            }
            if (enter_rc > 0) {
                to_submit = (static_cast<unsigned>(enter_rc) >= to_submit)
                                ? 0u
                                : (to_submit - static_cast<unsigned>(enter_rc));
            }
            unsigned cq_head = __atomic_load_n(uring_->cq_head, __ATOMIC_RELAXED);
            const unsigned cq_tail = __atomic_load_n(uring_->cq_tail, __ATOMIC_ACQUIRE);
            const unsigned cq_mask = *uring_->cq_mask;
            while (cq_head != cq_tail) {
                const io_uring_cqe & cqe = uring_->cqes[cq_head & cq_mask];
                const size_t ext_idx = static_cast<size_t>(cqe.user_data);
                const auto & ext = job.extents[ext_idx];
                const size_t expected_bytes = static_cast<size_t>(ext.num_blocks) * kBlockBytes;
                int ext_rc = 0;
                if (cqe.res < 0) {
                    ext_rc = cqe.res;
                } else if (static_cast<size_t>(cqe.res) < expected_bytes) {
                    const size_t got = static_cast<size_t>(cqe.res);
                    const off_t tail_off = static_cast<off_t>(ext.start_block * static_cast<uint64_t>(kBlockBytes) + got);
                    ext_rc = (job.op == IoOp::Read)
                                 ? pread_exact(fd_, ext.address + got, expected_bytes - got, tail_off)
                                 : pwrite_exact(fd_, ext.address + got, expected_bytes - got, tail_off);
                }
                for (uint32_t j = 0; j < ext.num_blocks; ++j) {
                    auto & st = job.results[ext.result_begin + j];
                    if (ext_rc == 0) {
                        st.code = IoCode::Success;
                        st.sys_errno = 0;
                    } else {
                        st.code = IoCode::IoError;
                        st.sys_errno = -ext_rc;
                        if (overall_rc == 0) overall_rc = ext_rc;
                    }
                }
                ++cq_head;
                ++completed;
            }
            __atomic_store_n(uring_->cq_head, cq_head, __ATOMIC_RELEASE);
        }
    }
    return overall_rc;
}
#endif

int MFlashKvSlab::execute_extents_posix(PendingJob & job) {
    int overall_rc = 0;
    for (const auto & ext : job.extents) {
        const off_t off = static_cast<off_t>(ext.start_block * static_cast<uint64_t>(kBlockBytes));
        const size_t bytes = static_cast<size_t>(ext.num_blocks) * kBlockBytes;
        const int rc = (job.op == IoOp::Read)
                           ? pread_exact(fd_, ext.address, bytes, off)
                           : pwrite_exact(fd_, ext.address, bytes, off);
        for (uint32_t j = 0; j < ext.num_blocks; ++j) {
            auto & st = job.results[ext.result_begin + j];
            if (rc == 0) {
                st.code = IoCode::Success;
                st.sys_errno = 0;
            } else {
                st.code = IoCode::IoError;
                st.sys_errno = -rc;
                if (overall_rc == 0) overall_rc = rc;
            }
        }
    }
    return overall_rc;
}

bool MFlashKvSlab::reopen_buffered_locked() {
    if (dir_fd_ < 0 || slab_basename_.empty()) return false;
    const int new_fd = open_reg_nofollow(dir_fd_, slab_basename_.c_str(), 0);
    if (new_fd < 0) return false;
    if (fd_ >= 0) ::close(fd_);
    fd_ = new_fd;
    using_direct_io_ = false;
    std::lock_guard<std::mutex> lk(mtx_);
    stats_.using_direct_io = false;
    ++stats_.direct_io_fallbacks;
    return true;
}

int MFlashKvSlab::execute_extents(PendingJob & job) {
    auto reset_results = [&]() {
        for (uint32_t i = 0; i < job.item_count; ++i) {
            job.results[i].code = IoCode::Pending;
            job.results[i].sys_errno = 0;
        }
    };

#ifdef __linux__
    if (using_io_uring_ && uring_) {
        const int urc = execute_extents_uring(job);
        if (urc == 0) {
            return 0;
        }
        // F9: runtime fallback when io_uring opcodes or O_DIRECT return EINVAL/EOPNOTSUPP/ENOSYS
        if (urc == -EINVAL || urc == -EOPNOTSUPP || urc == -ENOSYS) {
            close_uring();
            using_io_uring_ = false;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stats_.using_io_uring = false;
                ++stats_.uring_fallbacks;
            }
            reset_results();
            // Fall through to POSIX (which also handles runtime O_DIRECT EINVAL fallback)
        } else {
            return urc;
        }
    }
#endif

    int rc = execute_extents_posix(job);
    if (rc == -EINVAL && using_direct_io_ && cfg_.allow_buffered_fallback) {
        // F9: runtime O_DIRECT EINVAL fallback (e.g. overlay/ZFS/9p) -> reopen buffered and retry once
        if (reopen_buffered_locked()) {
            reset_results();
            rc = execute_extents_posix(job);
        }
    }
    return rc;
}

int MFlashKvSlab::open(const SlabConfig & cfg) {
    if (fd_ >= 0) return -EBUSY;
    if (cfg.path.empty() || cfg.total_blocks == 0) return -EINVAL;

    std::string dir_path;
    std::string base_name;
    if (!split_parent_basename(cfg.path, dir_path, base_name)) {
        return -EINVAL;
    }

    // F3: open parent dir safely (O_DIRECTORY|O_NOFOLLOW, owner check, 0700)
    int dfd = -1;
    const int drc = open_dir_secure(dir_path, /*create_if_missing=*/true, dfd);
    if (drc != 0) {
        return drc;
    }

    // F8: inter-process exclusive non-blocking flock on lock file in the same directory
    int lfd = -1;
    if (cfg.require_exclusive_lock) {
        const std::string lock_name = base_name + ".lock";
        lfd = open_reg_nofollow(dfd, lock_name.c_str(), 0);
        if (lfd < 0) {
            ::close(dfd);
            return lfd;
        }
        if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
            int err = (errno == EWOULDBLOCK || errno == EAGAIN) ? -EBUSY : -errno;
            ::close(lfd);
            ::close(dfd);
            return err;
        }
    }

    cfg_ = cfg;
    slab_basename_ = base_name;
    if (cfg_.max_coalesce_blocks == 0) cfg_.max_coalesce_blocks = 1;
    if (cfg_.wrr_high_weight == 0) cfg_.wrr_high_weight = 16;

    // F3: open slab with O_NOFOLLOW + 0600, verifying S_ISREG
    int extra = 0;
#ifdef O_DIRECT
    if (cfg_.direct_io) extra |= O_DIRECT;
#endif
    int fd = open_reg_nofollow(dfd, base_name.c_str(), extra);
#ifdef O_DIRECT
    if (fd < 0 && cfg_.direct_io && cfg_.allow_buffered_fallback &&
        (fd == -EINVAL || fd == -EOPNOTSUPP)) {
        fd = open_reg_nofollow(dfd, base_name.c_str(), 0);
        using_direct_io_ = false;
    } else if (fd >= 0) {
        using_direct_io_ = cfg_.direct_io;
    }
#else
    using_direct_io_ = false;
#endif
    if (fd < 0) {
        if (lfd >= 0) ::close(lfd);
        ::close(dfd);
        return fd;
    }

    // F12: statvfs free-space pre-check before ftruncate
    const uint64_t target_bytes = cfg_.total_blocks * static_cast<uint64_t>(kBlockBytes);
    if (cfg_.min_free_margin_bytes > 0) {
        struct stat st{};
        uint64_t existing_alloc = 0;
        if (::fstat(fd, &st) == 0 && st.st_blocks > 0) {
            existing_alloc = static_cast<uint64_t>(st.st_blocks) * 512ULL;
        }
        struct statvfs vfs{};
        if (::fstatvfs(dfd, &vfs) == 0) {
            const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
            const uint64_t need = (target_bytes > existing_alloc ? target_bytes - existing_alloc : 0) +
                                  cfg_.min_free_margin_bytes;
            if (avail < need) {
                ::close(fd);
                if (lfd >= 0) ::close(lfd);
                ::close(dfd);
                return -ENOSPC;
            }
        }
    }

    const off_t target_size = static_cast<off_t>(target_bytes);
    if (::ftruncate(fd, target_size) != 0) {
        int err = -errno;
        ::close(fd);
        if (lfd >= 0) ::close(lfd);
        ::close(dfd);
        return err;
    }
    dir_fd_ = dfd;
    lock_fd_ = lfd;
    fd_ = fd;

#ifdef __linux__
    if (cfg_.prefer_io_uring) {
        using_io_uring_ = (init_uring() == 0);
    } else {
        using_io_uring_ = false;
    }
#else
    using_io_uring_ = false;
#endif

    {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_ = false;
        high_budget_ = cfg_.wrr_high_weight;
        stats_ = {};
        stats_.using_io_uring = using_io_uring_;
        stats_.using_direct_io = using_direct_io_;
    }
    worker_ = std::thread(&MFlashKvSlab::worker_loop, this);
    return 0;
}

int MFlashKvSlab::purge_and_retruncate() {
    if (fd_ < 0) return -EINVAL;
    // Wait until worker queues drain by submitting a barrier empty batch
    IoBatch barrier{};
    auto h = submit_batch(barrier);
    if (h.valid()) (void) finish_batch(h);

    const off_t target_size = static_cast<off_t>(cfg_.total_blocks * static_cast<uint64_t>(kBlockBytes));
    if (::ftruncate(fd_, 0) != 0) return -errno;
    if (::ftruncate(fd_, target_size) != 0) return -errno;
    (void) ::fdatasync(fd_);
    return 0;
}

void MFlashKvSlab::close() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (fd_ < 0 && !worker_.joinable() && lock_fd_ < 0 && dir_fd_ < 0) return;
        stop_ = true;
    }
    worker_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
#ifdef __linux__
    close_uring();
#endif
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (lock_fd_ >= 0) {
        ::flock(lock_fd_, LOCK_UN);
        ::close(lock_fd_);
        lock_fd_ = -1;
    }
    if (dir_fd_ >= 0) {
        ::close(dir_fd_);
        dir_fd_ = -1;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    high_q_.clear();
    low_q_.clear();
    jobs_.clear();
}

int MFlashKvSlab::punch_hole(uint64_t start_block, uint64_t num_blocks) {
    if (fd_ < 0 || num_blocks == 0 || start_block >= cfg_.total_blocks ||
        num_blocks > cfg_.total_blocks - start_block) {
        return -EINVAL;
    }
    const off_t off = static_cast<off_t>(start_block * static_cast<uint64_t>(kBlockBytes));
    const off_t len = static_cast<off_t>(num_blocks * static_cast<uint64_t>(kBlockBytes));
#ifdef __linux__
    if (::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, off, len) == 0) {
        return 0;
    }
    if (errno != EOPNOTSUPP && errno != ENOSYS && errno != EINVAL) {
        // Fall through to zero overwrite to ensure bytes are cleared regardless of fs support
    }
#endif
    // Fallback: overwrite freed range with aligned zero blocks (works with O_DIRECT and buffered I/O)
    const size_t total_bytes = static_cast<size_t>(num_blocks) * kBlockBytes;
    const size_t chunk_bytes = std::min<size_t>(total_bytes, 64ULL * kBlockBytes);
    void * raw = nullptr;
    if (::posix_memalign(&raw, kBlockBytes, chunk_bytes) != 0 || !raw) {
        return -ENOMEM;
    }
    std::memset(raw, 0, chunk_bytes);
    int rc = 0;
    size_t done = 0;
    while (done < total_bytes) {
        const size_t step = std::min(chunk_bytes, total_bytes - done);
        rc = pwrite_exact(fd_, static_cast<const uint8_t *>(raw), step, off + static_cast<off_t>(done));
        if (rc != 0) break;
        done += step;
    }
    ::free(raw);
    return rc;
}

WaveHandle MFlashKvSlab::submit_batch(const IoBatch & batch) {
    if (fd_ < 0) return {};
    if (batch.count == 0) {
        auto job = std::make_shared<PendingJob>();
        job->done = true;
        job->status_rc = 0;
        std::lock_guard<std::mutex> lk(mtx_);
        job->id = next_job_id_++;
        jobs_[job->id] = job;
        return {job->id};
    }
    if (!batch.items || !batch.results) return {};

    bool invalid = false;
    for (uint32_t i = 0; i < batch.count; ++i) {
        batch.results[i] = {};
        const auto & req = batch.items[i];
        const bool bad_addr = (req.address == nullptr) ||
                              ((reinterpret_cast<uintptr_t>(req.address) & (kBlockBytes - 1)) != 0);
        const bool bad_blk = (req.block_id >= cfg_.total_blocks);
        if (bad_addr || bad_blk) {
            batch.results[i].code = IoCode::AlignError;
            batch.results[i].sys_errno = EINVAL;
            invalid = true;
        } else {
            batch.results[i].code = IoCode::Pending;
        }
    }
    if (invalid) {
        auto job = std::make_shared<PendingJob>();
        job->done = true;
        job->status_rc = -EINVAL;
        std::lock_guard<std::mutex> lk(mtx_);
        job->id = next_job_id_++;
        jobs_[job->id] = job;
        return {job->id};
    }

    auto job = std::make_shared<PendingJob>();
    job->op = batch.op;
    job->priority = batch.priority;
    job->item_count = batch.count;
    job->results = batch.results;

    uint32_t i = 0;
    while (i < batch.count) {
        CoalescedExtent ext;
        ext.start_block = batch.items[i].block_id;
        ext.address = batch.items[i].address;
        ext.result_begin = i;
        ext.num_blocks = 1;
        while (i + ext.num_blocks < batch.count && ext.num_blocks < cfg_.max_coalesce_blocks) {
            const auto & prev = batch.items[i + ext.num_blocks - 1];
            const auto & curr = batch.items[i + ext.num_blocks];
            if (curr.block_id == prev.block_id + 1 &&
                curr.address == prev.address + kBlockBytes) {
                ++ext.num_blocks;
            } else {
                break;
            }
        }
        job->extents.push_back(ext);
        i += ext.num_blocks;
    }

    std::lock_guard<std::mutex> lk(mtx_);
    job->id = next_job_id_++;
    stats_.raw_ops += batch.count;
    stats_.coalesced_ops += job->extents.size();
    jobs_[job->id] = job;
    if (job->priority == IoPriority::HighRead) {
        high_q_.push_back(job);
    } else {
        low_q_.push_back(job);
    }
    worker_cv_.notify_one();
    return {job->id};
}

int MFlashKvSlab::finish_batch(WaveHandle handle) {
    if (!handle.valid()) return -EINVAL;
    std::shared_ptr<PendingJob> job;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = jobs_.find(handle.id);
        if (it == jobs_.end()) return -ENOENT;
        job = it->second;
    }
    {
        std::unique_lock<std::mutex> jlk(job->job_mtx);
        job->job_cv.wait(jlk, [&] { return job->done; });
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        jobs_.erase(handle.id);
    }
    return job->status_rc;
}

void MFlashKvSlab::worker_loop() {
    while (true) {
        std::shared_ptr<PendingJob> job;
        bool is_high = true;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            worker_cv_.wait(lk, [&] { return stop_ || !high_q_.empty() || !low_q_.empty(); });
            if (stop_ && high_q_.empty() && low_q_.empty()) break;

            if (!high_q_.empty() && (low_q_.empty() || high_budget_ > 0)) {
                job = std::move(high_q_.front());
                high_q_.pop_front();
                is_high = true;
                if (high_budget_ > 0) --high_budget_;
            } else if (!low_q_.empty()) {
                job = std::move(low_q_.front());
                low_q_.pop_front();
                is_high = false;
                high_budget_ = cfg_.wrr_high_weight;
            }
        }
        if (!job) continue;

        const int rc = execute_extents(*job);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (is_high) {
                ++stats_.high_prio_dispatched;
            } else {
                ++stats_.low_prio_dispatched;
            }
            if (rc == 0) {
                if (job->op == IoOp::Read) {
                    stats_.reads_blocks += job->item_count;
                } else {
                    stats_.writes_blocks += job->item_count;
                }
            }
        }
        {
            std::lock_guard<std::mutex> jlk(job->job_mtx);
            job->status_rc = rc;
            job->done = true;
        }
        job->job_cv.notify_all();
    }
}

SlabStats MFlashKvSlab::stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return stats_;
}

} // namespace ggml_ssd::kv
