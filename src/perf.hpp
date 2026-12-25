#pragma once
// Hardware counters for `solve many ... perf=<file>`, read with perf_event_open (no perf tool needed).
// One counter set per OpenMP thread, user space only (exclude_kernel), which perf_event_paranoid <= 2 allows.
// Counted between perf_start() and perf_stop(): the solve only, not reading the MPS file.
// perf_stop writes one line per event, summed over threads, in `perf stat -x,` form: value,,event,running_ns,pct,,
// An event that could not be opened gets an empty value and a "# error" line; the solve itself is never stopped.
// Note: OpenMP threads that wait at a barrier spin, so cycles include waiting; cache counts are barely affected.
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <omp.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct PerfEvent { const char* name; uint32_t type; uint64_t config; };

// cycles and instructions use fixed counters; the other four fit the 4 general counters a hyperthread has,
// so the kernel does not have to time-share them.
static const PerfEvent PERF_EVENTS[] = {
    {"cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
    {"instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
    {"l2_rqsts.references", PERF_TYPE_RAW, 0xff24},  // Skylake: event 0x24, umask 0xff
    {"l2_rqsts.miss", PERF_TYPE_RAW, 0x3f24},        // Skylake: event 0x24, umask 0x3f
    {"LLC-loads", PERF_TYPE_HW_CACHE,
     PERF_COUNT_HW_CACHE_LL | (PERF_COUNT_HW_CACHE_OP_READ << 8) | (PERF_COUNT_HW_CACHE_RESULT_ACCESS << 16)},
    {"LLC-load-misses", PERF_TYPE_HW_CACHE,
     PERF_COUNT_HW_CACHE_LL | (PERF_COUNT_HW_CACHE_OP_READ << 8) | (PERF_COUNT_HW_CACHE_RESULT_MISS << 16)},
};
constexpr int PERF_NE = sizeof(PERF_EVENTS) / sizeof(PERF_EVENTS[0]);

static std::vector<int> perf_fd;     // perf_fd[t * PERF_NE + e]
static std::vector<std::string> perf_err;

inline void perf_start() {
    const int T = omp_get_max_threads();
    perf_fd.assign((size_t)T * PERF_NE, -1);
    perf_err.assign(PERF_NE, "");
    // pid 0 = the calling thread, so each thread of the OpenMP pool opens its own counters;
    // later parallel regions reuse these same pool threads.
    #pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num();
        for (int e = 0; e < PERF_NE; e++) {
            perf_event_attr a;
            memset(&a, 0, sizeof(a));
            a.size = sizeof(a);
            a.type = PERF_EVENTS[e].type;
            a.config = PERF_EVENTS[e].config;
            a.disabled = 1;
            a.exclude_kernel = 1;
            a.exclude_hv = 1;
            a.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
            int fd = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
            if (fd < 0) {
                #pragma omp critical(perf_err)
                if (perf_err[e].empty()) perf_err[e] = strerror(errno);
            }
            perf_fd[(size_t)t * PERF_NE + e] = fd;
        }
    }
    for (int fd : perf_fd)
        if (fd >= 0) { ioctl(fd, PERF_EVENT_IOC_RESET, 0); ioctl(fd, PERF_EVENT_IOC_ENABLE, 0); }
}

inline void perf_stop(const char* path) {
    for (int fd : perf_fd)
        if (fd >= 0) ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    FILE* f = fopen(path, "w");
    if (!f) { perror(path); }
    const int T = (int)(perf_fd.size() / PERF_NE);
    for (int e = 0; e < PERF_NE; e++) {
        double sum = 0, en = 0, run = 0;
        bool ok = perf_err[e].empty();
        for (int t = 0; t < T; t++) {
            int fd = perf_fd[(size_t)t * PERF_NE + e];
            if (fd < 0) continue;
            uint64_t v[3] = {0, 0, 0};  // value, time enabled, time running
            if (read(fd, v, sizeof(v)) != (ssize_t)sizeof(v)) { ok = false; continue; }
            if (v[2] > 0) sum += (double)v[0] * ((double)v[1] / (double)v[2]);  // scale if time-shared
            en += (double)v[1];
            run += (double)v[2];
            close(fd);
        }
        if (!f) continue;
        if (ok) fprintf(f, "%.0f,,%s,%.0f,%.2f,,\n", sum, PERF_EVENTS[e].name, run, en > 0 ? 100.0 * run / en : 0.0);
        else {
            fprintf(f, "# error %s: %s\n", PERF_EVENTS[e].name, perf_err[e].empty() ? "read failed" : perf_err[e].c_str());
            fprintf(f, ",,%s,0,0.00,,\n", PERF_EVENTS[e].name);
        }
    }
    if (f) fclose(f);
    perf_fd.clear();
}
