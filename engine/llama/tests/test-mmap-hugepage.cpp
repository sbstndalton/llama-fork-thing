#include "llama-mmap.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
static bool smaps_has_hg(const void * ptr) {
    const uintptr_t target = reinterpret_cast<uintptr_t>(ptr);
    std::ifstream f("/proc/self/smaps");
    std::string line;
    bool in_vma = false;
    while (std::getline(f, line)) {
        size_t dash = line.find('-');
        size_t sp = line.find(' ');
        if (dash != std::string::npos && sp != std::string::npos && dash < sp &&
            !line.empty() && ((line[0] >= '0' && line[0] <= '9') || (line[0] >= 'a' && line[0] <= 'f'))) {
            uintptr_t lo = std::strtoull(line.substr(0, dash).c_str(), nullptr, 16);
            uintptr_t hi = std::strtoull(line.substr(dash + 1, sp - dash - 1).c_str(), nullptr, 16);
            in_vma = (target >= lo && target < hi);
            continue;
        }
        if (in_vma && line.rfind("VmFlags:", 0) == 0) {
            std::istringstream iss(line.substr(8));
            std::string flag;
            while (iss >> flag) {
                if (flag == "hg") {
                    return true;
                }
            }
            return false;
        }
    }
    return false;
}
#endif

int main() {
#if !defined(__linux__)
    std::printf("SKIP: Linux-only MADV_HUGEPAGE test\n");
    return 77;
#else
    char tmpl[] = "/tmp/test-mmap-hugepage-XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        std::perror("mkstemp");
        return 1;
    }
    const size_t nbytes = 4 * 1024 * 1024; // 4 MiB
    std::vector<uint8_t> buf(nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        buf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    if (write(fd, buf.data(), nbytes) != static_cast<ssize_t>(nbytes)) {
        std::perror("write");
        close(fd);
        unlink(tmpl);
        return 1;
    }
    close(fd);

    int rc = 0;
    {
        setenv("LLAMA_MMAP_HUGEPAGE", "0", 1);
        llama_file f(tmpl, "rb");
        llama_mmap m(&f, 0, false);
        if (std::memcmp(m.addr(), buf.data(), nbytes) != 0) {
            std::fprintf(stderr, "FAIL: data mismatch with LLAMA_MMAP_HUGEPAGE=0\n");
            rc = 1;
        }
        if (smaps_has_hg(m.addr())) {
            std::fprintf(stderr, "FAIL: unexpected VmFlags hg when LLAMA_MMAP_HUGEPAGE=0\n");
            rc = 1;
        }
    }
    {
        setenv("LLAMA_MMAP_HUGEPAGE", "1", 1);
        llama_file f(tmpl, "rb");
        llama_mmap m(&f, 0, false);
        if (std::memcmp(m.addr(), buf.data(), nbytes) != 0) {
            std::fprintf(stderr, "FAIL: data mismatch with LLAMA_MMAP_HUGEPAGE=1\n");
            rc = 1;
        }
        if (!smaps_has_hg(m.addr())) {
            std::fprintf(stderr, "FAIL: expected VmFlags hg when LLAMA_MMAP_HUGEPAGE=1\n");
            rc = 1;
        }
    }
    unlink(tmpl);
    if (rc == 0) {
        std::printf("MMAP_HUGEPAGE_PASS (4 MiB byte-exact + VmFlags hg verified)\n");
    }
    return rc;
#endif
}
