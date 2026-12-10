// Simple, table-agnostic GPU hash table benchmark.
//
// A table plugs in through an adapter struct with host-side functions:
//
//   struct MyAdapter {
//       using table_t = ...;
//       static const char* name();
//       static table_t create(int n_keys);              // must hold n_keys distinct keys
//       static void    destroy(table_t& t);
//       static void    insert(table_t& t, const int* d_keys, const int* d_vals, int n);
//       static void    find  (table_t& t, const int* d_keys, int* d_out, int* d_found, int n);
//       static void    erase (table_t& t, const int* d_keys, int n);   // optional
//   };
//
// An adapter without erase() skips the erase test.
//
// Each function only launches kernels (no sync needed). Keys are in [0, 2^31),
// so negative values are free for sentinels (e.g. EMPTY=-1, ERASED=-2).
//
// Tests (N ops each, median of R runs):
//   insert     N distinct keys into an empty table
//   find_hit   N keys that are present
//   find_miss  N keys that are absent
//   erase      N keys that are present
//   insert_hot N inserts over only H distinct keys (contention)
//
// Built with -DCOUNT_PROBES (./probe_X, `make probes`), run_benchmark() instead counts the
// average probes and retries per operation of the same tests (see common/probes.cuh), untimed,
// and writes them to probes.csv. Tables that do not define PROBE_UNIT are skipped.
//
// --sms K runs everything on only K of the GPU's SMs (a CUDA green context, rounded up
// to the hardware's granularity) and writes to sm_sweep.csv with an extra "sms" column.

#pragma once
#include <cuda.h>             // driver API, for green contexts (link with -lcuda)
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "../common/probes.cuh"

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t e_ = (call);                                           \
        if (e_ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",               \
                         cudaGetErrorString(e_), __FILE__, __LINE__);      \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

struct BenchConfig {
    int n    = 1 << 22;   // operations per test
    int reps = 5;         // timed runs per test (median reported)
    int hot  = 1024;      // distinct keys in insert_hot
    int sms  = 0;         // > 0: use only this many SMs (green context)
    const char* csv = nullptr;   // default: results.csv, or sm_sweep.csv with --sms
};

inline BenchConfig parse_args(int argc, char** argv) {
    BenchConfig c;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : (std::exit(1), argv[0]); };
        if      (a == "--n")    c.n    = std::atoi(next());
        else if (a == "--reps") c.reps = std::atoi(next());
        else if (a == "--hot")  c.hot  = std::atoi(next());
        else if (a == "--sms")  c.sms  = std::atoi(next());
        else if (a == "--csv")  c.csv  = next();
        else {
            std::printf("usage: %s [--n N] [--reps R] [--hot H] [--sms K] [--csv FILE]\n", argv[0]);
            std::exit(a == "-h" || a == "--help" ? 0 : 1);
        }
    }
#ifdef COUNT_PROBES
    if (!c.csv) c.csv = "probes.csv";
#else
    if (!c.csv) c.csv = c.sms > 0 ? "sm_sweep.csv" : "results.csv";
#endif
    return c;
}

#define CU_CHECK(call)                                                     \
    do {                                                                   \
        CUresult r_ = (call);                                              \
        if (r_ != CUDA_SUCCESS) {                                          \
            const char* s_ = "?";                                          \
            cuGetErrorString(r_, &s_);                                     \
            std::fprintf(stderr, "CUDA driver error %s at %s:%d\n",        \
                         s_, __FILE__, __LINE__);                          \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

// Restrict this process to (at least) `want` SMs of GPU 0 and return the actual count.
// A green context owning those SMs is converted to an ordinary context and made
// current, so every later runtime call (default-stream kernels, memcpy, events,
// libraries such as cuco and thrust) runs on those SMs without code changes.
inline int limit_sms(int want) {
    CU_CHECK(cuInit(0));
    CUdevice dev;
    CU_CHECK(cuDeviceGet(&dev, 0));
    CUdevResource all, part;
    CU_CHECK(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
    if (want > (int)all.sm.smCount) want = (int)all.sm.smCount;
    // A green context even for the whole GPU, so every point of a sweep runs the same way.
    unsigned groups = 1;
    CU_CHECK(cuDevSmResourceSplitByCount(&part, &groups, &all, nullptr, 0, (unsigned)want));
    CUdevResourceDesc desc;
    CU_CHECK(cuDevResourceGenerateDesc(&desc, &part, 1));
    CUgreenCtx green;
    CU_CHECK(cuGreenCtxCreate(&green, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CUcontext ctx;
    CU_CHECK(cuCtxFromGreenCtx(&ctx, green));
    CU_CHECK(cuCtxSetCurrent(ctx));
    return (int)part.sm.smCount;      // lives until the process exits
}

// ------------------------------------------------------------------ helpers

inline int* dev_upload(const std::vector<int>& h) {
    int* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
    return d;
}

inline std::vector<int> dev_download(const int* d, int n) {
    std::vector<int> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost));
    return h;
}

struct GpuTimer {
    cudaEvent_t a, b;
    GpuTimer()  { CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); }
    ~GpuTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { CUDA_CHECK(cudaEventRecord(a)); }
    float stop() {
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaGetLastError());
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

inline float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// 2N distinct keys in [0, 2^31): first N are "present", last N are "absent".
// Multiplying by an odd constant mod 2^31 is a bijection, so keys stay distinct
// while looking random to the table.
inline void make_keys(int n, std::vector<int>& present, std::vector<int>& absent) {
    std::vector<unsigned> ids(2 * (size_t)n);
    std::iota(ids.begin(), ids.end(), 0u);
    std::shuffle(ids.begin(), ids.end(), std::mt19937(12345));
    present.resize(n);
    absent.resize(n);
    for (int i = 0; i < n; i++) {
        present[i] = (int)((ids[i]     * 2654435761u) & 0x7fffffffu);
        absent[i]  = (int)((ids[n + i] * 2654435761u) & 0x7fffffffu);
    }
}

// ------------------------------------------------------------------ driver

// optional adapter function: erase() (without it, the erase test is skipped)
template <class A, class = void>
struct has_erase : std::false_type {};
template <class A>
struct has_erase<A, std::void_t<decltype(&A::erase)>> : std::true_type {};

#ifdef COUNT_PROBES
// The tests of run_benchmark(), each run once and untimed, with the probe and retry counters
// reset before and read after the measured call. One row per test in cfg.csv.
template <class A>
void run_probe_count(const BenchConfig& cfg) {
#ifndef PROBE_UNIT
    std::printf("table: %s: not instrumented for probe counting (no PROBE_UNIT): skipped\n\n",
                A::name());
#else
    using table_t = typename A::table_t;
    const int n = cfg.n;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("table: %s | GPU: %s | N = %d | probe = %s\n\n", A::name(), prop.name, n, PROBE_UNIT);
    std::printf("  %-11s %12s %12s   %s\n", "test", "probes/op", "retries/op", "check");

    std::vector<int> h_keys, h_absent;
    make_keys(n, h_keys, h_absent);
    std::vector<int> h_vals(n), h_hot(n);
    for (int i = 0; i < n; i++) { h_vals[i] = i; h_hot[i] = h_keys[i % cfg.hot]; }
    int* d_keys   = dev_upload(h_keys);
    int* d_absent = dev_upload(h_absent);
    int* d_vals   = dev_upload(h_vals);
    int* d_hot    = dev_upload(h_hot);
    int *d_out, *d_found;
    CUDA_CHECK(cudaMalloc(&d_out,   n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_found, n * sizeof(int)));
    auto count_found = [&](int m) {
        std::vector<int> f = dev_download(d_found, m);
        return (long)std::count(f.begin(), f.end(), 1);
    };

    FILE* csv = std::fopen(cfg.csv, "a");
    if (csv) {
        std::fseek(csv, 0, SEEK_END);
        if (std::ftell(csv) == 0)
            std::fprintf(csv, "gpu,table,test,n,probes,retries,probes_per_op,retries_per_op,unit\n");
    }
    // counts of the work done by `run` (n operations), reported per operation
    auto measure = [&](const char* test, long ops, auto&& run, auto&& check) {
        CUDA_CHECK(cudaDeviceSynchronize());
        probes_reset();
        run();
        unsigned long long p = 0, r = 0;
        probes_read(&p, &r);
        CUDA_CHECK(cudaGetLastError());
        const bool ok = check();
        std::printf("  %-11s %12.3f %12.3f   %s\n", test, (double)p / ops, (double)r / ops,
                    ok ? "ok" : "FAIL");
        if (csv)
            std::fprintf(csv, "%s,%s,%s,%ld,%llu,%llu,%.6f,%.6f,%s\n", prop.name, A::name(), test,
                         ops, p, r, (double)p / ops, (double)r / ops, PROBE_UNIT);
    };

    table_t t = A::create(n);
    measure("insert", n, [&] { A::insert(t, d_keys, d_vals, n); }, [] { return true; });
    measure("find_hit", n, [&] { A::find(t, d_keys, d_out, d_found, n); },
            [&] { return count_found(n) == n && dev_download(d_out, n) == h_vals; });
    measure("find_miss", n, [&] { A::find(t, d_absent, d_out, d_found, n); },
            [&] { return count_found(n) == 0; });
    A::destroy(t);

    if constexpr (has_erase<A>::value) {
        table_t te = A::create(n);
        A::insert(te, d_keys, d_vals, n);       // not counted (reset in measure)
        measure("erase", n, [&] { A::erase(te, d_keys, n); }, [&] {
            A::find(te, d_keys, d_out, d_found, n);
            CUDA_CHECK(cudaDeviceSynchronize());
            return count_found(n) == 0;
        });
        A::destroy(te);
    }

    table_t th = A::create(cfg.hot);
    measure("insert_hot", n, [&] { A::insert(th, d_hot, d_vals, n); }, [&] {
        A::find(th, d_hot, d_out, d_found, cfg.hot);
        CUDA_CHECK(cudaDeviceSynchronize());
        return count_found(cfg.hot) == cfg.hot;
    });
    A::destroy(th);
    std::printf("\n  (results appended to %s)\n\n", cfg.csv);

    if (csv) std::fclose(csv);
    CUDA_CHECK(cudaFree(d_keys)); CUDA_CHECK(cudaFree(d_absent));
    CUDA_CHECK(cudaFree(d_vals)); CUDA_CHECK(cudaFree(d_hot));
    CUDA_CHECK(cudaFree(d_out));  CUDA_CHECK(cudaFree(d_found));
#endif
}
#endif

template <class A>
void run_benchmark(const BenchConfig& cfg) {
#ifdef COUNT_PROBES
    run_probe_count<A>(cfg);
#else
    using table_t = typename A::table_t;
    const int n = cfg.n;
    const int sms = cfg.sms > 0 ? limit_sms(cfg.sms) : 0;   // before any other CUDA call

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("table: %s | GPU: %s | N = %d | reps = %d", A::name(), prop.name, n, cfg.reps);
    if (sms) std::printf(" | SMs = %d of %d", sms, prop.multiProcessorCount);
    std::printf("\n\n");
    std::printf("  %-11s %10s %10s   %s\n", "test", "ms", "Mops/s", "check");

    // inputs
    std::vector<int> h_keys, h_absent;
    make_keys(n, h_keys, h_absent);
    std::vector<int> h_vals(n);
    for (int i = 0; i < n; i++) h_vals[i] = i;
    std::vector<int> h_hot(n);
    for (int i = 0; i < n; i++) h_hot[i] = h_keys[i % cfg.hot];

    int* d_keys   = dev_upload(h_keys);
    int* d_absent = dev_upload(h_absent);
    int* d_vals   = dev_upload(h_vals);
    int* d_hot    = dev_upload(h_hot);
    int *d_out, *d_found;
    CUDA_CHECK(cudaMalloc(&d_out,   n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_found, n * sizeof(int)));

    FILE* csv = std::fopen(cfg.csv, "a");
    if (csv) {
        std::fseek(csv, 0, SEEK_END);
        if (std::ftell(csv) == 0)
            std::fprintf(csv, sms ? "gpu,table,test,n,ms,mops,sms\n" : "gpu,table,test,n,ms,mops\n");
    }
    auto report = [&](const char* test, float ms, int ops, bool ok) {
        std::printf("  %-11s %10.3f %10.1f   %s\n", test, ms, ops / ms / 1e3, ok ? "ok" : "FAIL");
        if (!csv) return;
        std::fprintf(csv, "%s,%s,%s,%d,%.4f,%.2f", prop.name, A::name(), test, ops, ms, ops / ms / 1e3);
        if (sms) std::fprintf(csv, ",%d", sms);
        std::fprintf(csv, "\n");
    };
    auto count_found = [&] {
        std::vector<int> f = dev_download(d_found, n);
        return (long)std::count(f.begin(), f.end(), 1);
    };

    GpuTimer timer;

    // warm-up (first launch pays module load and clock ramp-up)
    { 
        table_t t = A::create(n); 
        A::insert(t, d_keys, d_vals, n); 
        CUDA_CHECK(cudaDeviceSynchronize()); 
        A::destroy(t); 
    }

    // insert: fresh table each run
    std::vector<float> ms;
    for (int r = 0; r < cfg.reps; r++) {
        table_t t = A::create(n);
        CUDA_CHECK(cudaDeviceSynchronize());
        timer.start();
        A::insert(t, d_keys, d_vals, n);
        ms.push_back(timer.stop());
        A::destroy(t);
    }
    table_t t = A::create(n);
    A::insert(t, d_keys, d_vals, n);
    A::find(t, d_keys, d_out, d_found, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    bool insert_ok = count_found() == n && dev_download(d_out, n) == h_vals;
    report("insert", median(ms), n, insert_ok);

    // find_hit / find_miss: same filled table
    ms.clear();
    for (int r = 0; r < cfg.reps; r++) { timer.start(); A::find(t, d_keys, d_out, d_found, n); ms.push_back(timer.stop()); }
    bool hit_ok = count_found() == n && dev_download(d_out, n) == h_vals;
    report("find_hit", median(ms), n, hit_ok);

    ms.clear();
    for (int r = 0; r < cfg.reps; r++) { timer.start(); A::find(t, d_absent, d_out, d_found, n); ms.push_back(timer.stop()); }
    report("find_miss", median(ms), n, count_found() == 0);
    A::destroy(t);

    // erase: refill a fresh table each run (untimed), time only the erase
    if constexpr (has_erase<A>::value) {
        ms.clear();
        bool erase_ok = true;
        for (int r = 0; r < cfg.reps; r++) {
            table_t te = A::create(n);
            A::insert(te, d_keys, d_vals, n);
            CUDA_CHECK(cudaDeviceSynchronize());
            timer.start();
            A::erase(te, d_keys, n);
            ms.push_back(timer.stop());
            if (r == 0) { A::find(te, d_keys, d_out, d_found, n); CUDA_CHECK(cudaDeviceSynchronize()); erase_ok = count_found() == 0; }
            A::destroy(te);
        }
        report("erase", median(ms), n, erase_ok);
    }

    // insert_hot: N inserts over only `hot` distinct keys
    ms.clear();
    bool hot_ok = true;
    for (int r = 0; r < cfg.reps; r++) {
        table_t th = A::create(cfg.hot);
        CUDA_CHECK(cudaDeviceSynchronize());
        timer.start();
        A::insert(th, d_hot, d_vals, n);
        ms.push_back(timer.stop());
        if (r == 0) {   // every hot key present, value written by some insert of that key
            A::find(th, d_hot, d_out, d_found, cfg.hot);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int> f = dev_download(d_found, cfg.hot), o = dev_download(d_out, cfg.hot);
            for (int i = 0; i < cfg.hot; i++)
                if (!f[i] || o[i] < 0 || o[i] >= n || o[i] % cfg.hot != i) hot_ok = false;
        }
        A::destroy(th);
    }
    report("insert_hot", median(ms), n, hot_ok);
    std::printf("\n  (insert_hot: %d distinct keys; results appended to %s)\n", cfg.hot, cfg.csv);

    if (csv) std::fclose(csv);
    CUDA_CHECK(cudaFree(d_keys)); CUDA_CHECK(cudaFree(d_absent));
    CUDA_CHECK(cudaFree(d_vals)); CUDA_CHECK(cudaFree(d_hot));
    CUDA_CHECK(cudaFree(d_out));  CUDA_CHECK(cudaFree(d_found));
#endif
}
