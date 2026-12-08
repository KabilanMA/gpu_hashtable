// Mixed-operation benchmark for cpu/lfcpu_ht.hpp (split-ordered lock-free map): finds,
// inserts and erases run concurrently (see bench/mix_workload.hpp for the workload).
//
// The CPU counterpart of "one kernel launch per batch": T threads are started once,
// each runs its contiguous share of a batch, and all meet at a barrier before the next
// batch. The clock runs from releasing the threads to the end of the last batch, so it
// includes the barriers, just as the GPU time includes the launches.
//
//   ./mix_cpu_lockfree [--prefill P] [--n N] [--batch B] [--mix F,I,E] [--hit PCT]
//                      [--reps R] [--seed S] [--csv FILE] [--threads T]
#include "../cpu/lfcpu_ht.hpp"
#include "mix_workload.hpp"

#include <atomic>
#include <chrono>
#include <fstream>
#include <thread>

using Map = lfcpu::SplitOrderedMap;
static constexpr int THRESHOLD = 4;   // book: average bucket load before doubling

// Pre-sized for every key the run can hold, like the GPU table; grows if needed anyway.
static Map* create(long keys) {
    uint32_t b = 2;
    while ((long)b * THRESHOLD < keys) b <<= 1;
    return new Map(b, THRESHOLD);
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

// Sense-reversing barrier.
class SpinBarrier {
public:
    explicit SpinBarrier(int n) : n_(n) {}
    void wait() {
        const int sense = phase_.load(std::memory_order_relaxed);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
            arrived_.store(0, std::memory_order_relaxed);
            phase_.store(sense + 1, std::memory_order_release);
        } else {
            // spin, then yield: if another process takes a core, a pure spin would stall
            // every thread until the descheduled one runs again
            for (int i = 0; phase_.load(std::memory_order_acquire) == sense; i++)
                if (i >= 1024) std::this_thread::yield();
        }
    }
private:
    const int n_;
    alignas(64) std::atomic<int> arrived_{0};
    alignas(64) std::atomic<int> phase_{0};
};

// Run phases 0..phases-1; in phase p every thread calls body(p, t, T). Returns the ms
// from releasing the threads until the last phase is done. Only the T workers spin at the
// barrier (a spinning timing thread would oversubscribe the cores); worker 0 keeps time.
template <class F>
static float run_phases(int T, int phases, F body) {
    SpinBarrier bar(T);
    std::chrono::steady_clock::time_point t0, t1;
    std::vector<std::thread> pool;
    for (int t = 0; t < T; t++)
        pool.emplace_back([&, t] {
            bar.wait();                                   // all threads started
            if (t == 0) t0 = std::chrono::steady_clock::now();
            for (int p = 0; p < phases; p++) { body(p, t, T); bar.wait(); }
            if (t == 0) t1 = std::chrono::steady_clock::now();
        });
    for (auto& th : pool) th.join();
    return std::chrono::duration<float, std::milli>(t1 - t0).count();
}

int main(int argc, char** argv) {
    MixConfig cfg = parse_mix_args(argc, argv, true);
    const int T = cfg.threads > 0 ? cfg.threads : (int)std::thread::hardware_concurrency();
    const char* name = "splitorder_cpu";
    const std::string cpu = cpu_name();
    char units[64];
    std::snprintf(units, sizeof units, "threads = %d", T);
    mix_print_header(cfg, name, cpu.c_str(), units);

    Workload w = make_workload(cfg);
    const int n = cfg.n, P = cfg.prefill, B = cfg.batch;
    const int batches = (n + B - 1) / B;
    std::vector<int> res(n), out(n);

    std::vector<float> ms;
    bool ok = true;
    for (int r = -1; r < cfg.reps; r++) {          // r = -1: warm-up, not reported
        Map* m = create((long)P + w.n_insert);
        run_phases(T, 1, [&](int, int t, int T_) {   // pre-fill (untimed)
            const int b = (int)((long)P * t / T_), e = (int)((long)P * (t + 1) / T_);
            for (int i = b; i < e; i++) m->insert(w.prefill_keys[i], w.prefill_vals[i]);
        });

        float t_ms = run_phases(T, batches, [&](int p, int t, int T_) {
            const int s = p * B, len = std::min(B, n - s);
            const int b = s + (int)((long)len * t / T_), e = s + (int)((long)len * (t + 1) / T_);
            for (int i = b; i < e; i++) {
                const int k = w.key[i];
                switch (w.op[i]) {
                    case OP_FIND:   res[i] = m->find(k, &out[i]); break;
                    case OP_INSERT: res[i] = m->insert(k, w.val[i]); break;
                    default:        res[i] = m->erase(k); break;
                }
            }
        });
        if (r >= 0) ms.push_back(t_ms);

        if (r == 0) {   // check the first timed run
            ok = check_ops(w, res, out);
            if (m->size() != (long)w.final_live.size()) {
                std::fprintf(stderr, "  size %ld (expected %zu)\n", m->size(), w.final_live.size());
                ok = false;
            }
            long bad = 0;
            int v;
            for (int k : w.final_live) if (!m->find(k, &v) || v != val_of(k)) bad++;
            for (int k : w.final_dead) if (m->find(k, &v)) bad++;
            if (bad) { std::fprintf(stderr, "  final state: %ld keys wrong\n", bad); ok = false; }
        }
        delete m;
    }

    const float med = mix_median(ms);
    std::printf("  %10.3f ms  %10.1f Mops/s   %s   (find %ld, insert %ld, erase %ld; results "
                "appended to %s)\n\n", med, n / med / 1e3, ok ? "ok" : "FAIL", w.n_find,
                w.n_insert, w.n_erase, cfg.csv);
    mix_csv_row(cfg, cpu.c_str(), name, T, med, ok);
    return ok ? 0 : 1;
}
