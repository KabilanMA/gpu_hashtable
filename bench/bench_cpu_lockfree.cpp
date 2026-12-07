// CPU benchmark for cpu/lfcpu_ht.hpp (AMP Section 13.3 split-ordered lock-free hash map).
//
// Mirrors bench/bench_common.cuh so the numbers are directly comparable with the GPU
// tables: same keys (make_keys), same five tests, same checks, same CSV columns
// (the "gpu" column holds the CPU model). The N operations of a test are split into
// contiguous blocks over T threads (default: all hardware threads). Thread creation is
// not timed: threads are started, wait on a flag, and the clock runs from releasing the
// flag until the last thread finishes.
//
//   ./bench_cpu_lockfree [--n N] [--reps R] [--hot H] [--csv FILE] [--threads T]
//
// Giving --threads makes the run part of a thread sweep (see `make sweep`): results go to
// cpu_sweep.csv instead of results.csv, with an extra `threads` column.

#include "../cpu/lfcpu_ht.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct BenchConfig {
    int n = 1 << 22;
    int reps = 5;
    int hot = 1024;
    int threads = (int)std::thread::hardware_concurrency();
    bool sweep = false;                 // --threads given: write cpu_sweep.csv with a threads column
    const char* csv = nullptr;          // default results.csv, or cpu_sweep.csv with --threads
};

static BenchConfig parse_args(int argc, char** argv) {
    BenchConfig c;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : (std::exit(1), argv[0]); };
        if      (a == "--n")       c.n = std::atoi(next());
        else if (a == "--reps")    c.reps = std::atoi(next());
        else if (a == "--hot")     c.hot = std::atoi(next());
        else if (a == "--threads") { c.threads = std::atoi(next()); c.sweep = true; }
        else if (a == "--csv")     c.csv = next();
        else {
            std::printf("usage: %s [--n N] [--reps R] [--hot H] [--threads T] [--csv FILE]\n", argv[0]);
            std::exit(a == "-h" || a == "--help" ? 0 : 1);
        }
    }
    if (c.threads < 1) c.threads = 1;
    if (!c.csv) c.csv = c.sweep ? "cpu_sweep.csv" : "results.csv";
    return c;
}

// Identical to make_keys in bench_common.cuh (kept in sync by hand: that header needs CUDA).
static void make_keys(int n, std::vector<int>& present, std::vector<int>& absent) {
    std::vector<unsigned> ids(2 * (size_t)n);
    std::iota(ids.begin(), ids.end(), 0u);
    std::shuffle(ids.begin(), ids.end(), std::mt19937(12345));
    present.resize(n);
    absent.resize(n);
    for (int i = 0; i < n; i++) {
        present[i] = (int)((ids[i] * 2654435761u) & 0x7fffffffu);
        absent[i] = (int)((ids[n + i] * 2654435761u) & 0x7fffffffu);
    }
}

static float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static std::string cpu_name() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0) {
            std::string s = line.substr(line.find(':') + 2);
            std::replace(s.begin(), s.end(), ',', ' ');
            return s;
        }
    return "cpu";
}

// Run body(begin, end) on T threads over [0, n); returns milliseconds.
template <class F>
static float parallel_for(int threads, int n, F body) {
    std::atomic<bool> go{false};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) {
        int b = (int)((long)n * t / threads), e = (int)((long)n * (t + 1) / threads);
        pool.emplace_back([&, b, e] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            body(b, e);
        });
    }
    auto t0 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto& th : pool) th.join();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<float, std::milli>(t1 - t0).count();
}

using Map = lfcpu::SplitOrderedMap;
static constexpr int THRESHOLD = 4;  // book: average bucket load before doubling

// Pre-sized like the GPU tables (n keys at THRESHOLD per bucket); the table still grows
// by the book's policy if more keys arrive.
static Map* create(int n) {
    uint32_t b = 2;
    while ((long)b * THRESHOLD < n) b <<= 1;
    return new Map(b, THRESHOLD);
}

int main(int argc, char** argv) {
    BenchConfig cfg = parse_args(argc, argv);
    const int n = cfg.n, T = cfg.threads;
    const char* name = "splitorder_cpu";
    std::string cpu = cpu_name();
    std::printf("table: %s | CPU: %s | threads = %d | N = %d | reps = %d\n\n", name, cpu.c_str(), T, n,
                cfg.reps);
    std::printf("  %-11s %10s %10s   %s\n", "test", "ms", "Mops/s", "check");

    std::vector<int> keys, absent;
    make_keys(n, keys, absent);
    std::vector<int> vals(n), hot(n), out(n), found(n);
    for (int i = 0; i < n; i++) vals[i] = i;
    for (int i = 0; i < n; i++) hot[i] = keys[i % cfg.hot];

    FILE* csv = std::fopen(cfg.csv, "a");
    if (csv) {
        std::fseek(csv, 0, SEEK_END);
        if (std::ftell(csv) == 0) std::fprintf(csv, cfg.sweep ? "gpu,table,test,n,ms,mops,threads\n"
                                                          : "gpu,table,test,n,ms,mops\n");
    }
    auto report = [&](const char* test, float ms, int ops, bool ok) {
        std::printf("  %-11s %10.3f %10.1f   %s\n", test, ms, ops / ms / 1e3, ok ? "ok" : "FAIL");
        if (!csv) return;
        std::fprintf(csv, "%s,%s,%s,%d,%.4f,%.2f", cpu.c_str(), name, test, ops, ms, ops / ms / 1e3);
        if (cfg.sweep) std::fprintf(csv, ",%d", T);
        std::fprintf(csv, "\n");
    };
    auto do_insert = [&](Map* m, const std::vector<int>& k) {
        return parallel_for(T, n, [&](int b, int e) { for (int i = b; i < e; i++) m->insert(k[i], vals[i]); });
    };
    auto do_find = [&](Map* m, const std::vector<int>& k, int cnt) {
        return parallel_for(T, cnt, [&](int b, int e) {
            for (int i = b; i < e; i++) found[i] = m->find(k[i], &out[i]);
        });
    };
    auto count_found = [&] { return (long)std::count(found.begin(), found.end(), 1); };
    auto vals_match = [&] { return std::equal(vals.begin(), vals.end(), out.begin()); };

    { Map* m = create(n); do_insert(m, keys); delete m; }  // warm-up (page faults, clocks)

    // insert: fresh table each run
    std::vector<float> ms;
    for (int r = 0; r < cfg.reps; r++) { Map* m = create(n); ms.push_back(do_insert(m, keys)); delete m; }
    Map* m = create(n);
    do_insert(m, keys);
    do_find(m, keys, n);
    report("insert", median(ms), n, count_found() == n && vals_match() && m->size() == n);

    // find_hit / find_miss on the same filled table
    ms.clear();
    for (int r = 0; r < cfg.reps; r++) ms.push_back(do_find(m, keys, n));
    report("find_hit", median(ms), n, count_found() == n && vals_match());
    ms.clear();
    for (int r = 0; r < cfg.reps; r++) ms.push_back(do_find(m, absent, n));
    report("find_miss", median(ms), n, count_found() == 0);
    delete m;

    // erase: refill a fresh table each run (untimed), time only the erase
    ms.clear();
    bool erase_ok = true;
    for (int r = 0; r < cfg.reps; r++) {
        Map* me = create(n);
        do_insert(me, keys);
        ms.push_back(parallel_for(T, n, [&](int b, int e) { for (int i = b; i < e; i++) me->erase(keys[i]); }));
        if (r == 0) { do_find(me, keys, n); erase_ok = count_found() == 0 && me->size() == 0; }
        delete me;
    }
    report("erase", median(ms), n, erase_ok);

    // insert_hot: N inserts over only `hot` distinct keys
    ms.clear();
    bool hot_ok = true;
    for (int r = 0; r < cfg.reps; r++) {
        Map* mh = create(cfg.hot);
        ms.push_back(do_insert(mh, hot));
        if (r == 0) {
            do_find(mh, hot, cfg.hot);
            for (int i = 0; i < cfg.hot; i++)
                if (!found[i] || out[i] < 0 || out[i] >= n || out[i] % cfg.hot != i) hot_ok = false;
            hot_ok = hot_ok && mh->size() == cfg.hot;
        }
        delete mh;
    }
    report("insert_hot", median(ms), n, hot_ok);
    std::printf("\n  (insert_hot: %d distinct keys; results appended to %s)\n", cfg.hot, cfg.csv);

    if (csv) std::fclose(csv);
    return 0;
}
