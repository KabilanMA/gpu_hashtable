// GPU driver for the mixed find/insert/erase benchmark (workload: bench/mix_workload.hpp).
//
// A table plugs in with the adapter of bench/bench_common.cuh (create, destroy, insert,
// find, erase). Two ways to run a batch:
//   concurrent  the adapter also has
//                 static void mixed(table_t&, const int* op, const int* key,
//                                   const int* val, int* res, int* out, int n);
//                 static long size(table_t&);
//               and runs all ops of a batch in one kernel. Every op's result is checked.
//   phased      no mixed(): each batch runs as three calls (find, insert, erase), over
//               the batch's ops grouped by type. Keys are disjoint within a batch, so
//               the outcome is the same; only the finds' results are checked per op
//               (insert/erase don't report them), plus the final state. If the adapter
//               has insert_new() (insert of absent keys), the phase uses it.
// The table is created for every key the run can hold (pre-fill + all inserts), so no
// table resizes inside a timed batch. Usage: int main(...) { return run_mixed<A>(argc, argv); }
#pragma once
#include "bench_common.cuh"
#include "mix_workload.hpp"

#include <type_traits>

template <class A, class = void>
struct has_mixed : std::false_type {};
template <class A>
struct has_mixed<A, std::void_t<decltype(&A::mixed)>> : std::true_type {};

// optional: insert of keys known to be absent (used instead of insert() when present)
template <class A, class = void>
struct has_insert_new : std::false_type {};
template <class A>
struct has_insert_new<A, std::void_t<decltype(&A::insert_new)>> : std::true_type {};

template <class A>
int run_mixed(int argc, char** argv) {
    using table_t = typename A::table_t;
    constexpr bool concurrent = has_mixed<A>::value;
    MixConfig cfg = parse_mix_args(argc, argv, false);
    const int sms = cfg.sms > 0 ? limit_sms(cfg.sms) : 0;   // before any other CUDA call
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    char units[96];
    std::snprintf(units, sizeof units, "SMs = %d of %d | %s", sms ? sms : prop.multiProcessorCount,
                  prop.multiProcessorCount,
                  concurrent ? "one kernel per batch" : "phased: find, insert, erase kernels per batch");
    mix_print_header(cfg, A::name(), prop.name, units);

    Workload w = make_workload(cfg);
    const int n = cfg.n, P = cfg.prefill;
    const long keys = (long)P + w.n_insert;

    // phased: per batch, ops grouped by type; perm[j] = original index of grouped op j
    std::vector<int> perm(n), gkey(n), gval(n);
    std::vector<int> nf, ni, ne;    // per batch counts
    if (!concurrent) {
        for (int s = 0; s < n; s += cfg.batch) {
            const int b = std::min(cfg.batch, n - s);
            int j = s, c[3] = {0, 0, 0};
            for (int o = OP_FIND; o <= OP_ERASE; o++)
                for (int i = s; i < s + b; i++)
                    if (w.op[i] == o) { perm[j] = i; gkey[j] = w.key[i]; gval[j] = w.val[i]; j++; c[o]++; }
            nf.push_back(c[0]); ni.push_back(c[1]); ne.push_back(c[2]);
        }
    }

    int* d_pk = dev_upload(w.prefill_keys.empty() ? std::vector<int>{0} : w.prefill_keys);
    int* d_pv = dev_upload(w.prefill_vals.empty() ? std::vector<int>{0} : w.prefill_vals);
    int* d_op  = dev_upload(w.op);
    int* d_key = dev_upload(concurrent ? w.key : gkey);
    int* d_val = dev_upload(concurrent ? w.val : gval);
    int *d_res, *d_out;
    CUDA_CHECK(cudaMalloc(&d_res, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));

    GpuTimer timer;
    std::vector<float> ms;
    bool ok = true;
    for (int r = -1; r < cfg.reps; r++) {          // r = -1: warm-up, not reported
        table_t t = A::create((int)std::max(1L, keys));
        if (P) A::insert(t, d_pk, d_pv, P);
        CUDA_CHECK(cudaDeviceSynchronize());

        timer.start();
        for (int s = 0, bi = 0; s < n; s += cfg.batch, bi++) {
            const int b = std::min(cfg.batch, n - s);
            if constexpr (concurrent) {
                A::mixed(t, d_op + s, d_key + s, d_val + s, d_res + s, d_out + s, b);
            } else {
                const int f = nf[bi], i = ni[bi], e = ne[bi];
                if (f) A::find(t, d_key + s, d_out + s, d_res + s, f);
                if (i) {   // the workload's inserts are all fresh keys
                    if constexpr (has_insert_new<A>::value) A::insert_new(t, d_key + s + f, d_val + s + f, i);
                    else                                    A::insert(t, d_key + s + f, d_val + s + f, i);
                }
                if (e) A::erase(t, d_key + s + f + i, e);
            }
        }
        float t_ms = timer.stop();
        if (r >= 0) ms.push_back(t_ms);

        if (r == 0) {   // check the first timed run
            std::vector<int> res = dev_download(d_res, n), out = dev_download(d_out, n);
            if (!concurrent) {   // back to op order; inserts/erases report nothing
                std::vector<int> r2(w.exp_res), o2(n, 0);
                for (int j = 0; j < n; j++)
                    if (w.op[perm[j]] == OP_FIND) { r2[perm[j]] = res[j]; o2[perm[j]] = out[j]; }
                res.swap(r2);
                out.swap(o2);
            }
            ok = check_ops(w, res, out);
            if constexpr (concurrent) {
                const long size = A::size(t);
                if (size != (long)w.final_live.size()) {
                    std::fprintf(stderr, "  size %ld (expected %zu)\n", size, w.final_live.size());
                    ok = false;
                }
            }
            // final state: every live key found with its value, every dead key absent
            for (const std::vector<int>* set : {&w.final_live, &w.final_dead}) {
                const int m = (int)set->size();
                if (!m) continue;
                int* d_k = dev_upload(*set);
                int *d_o, *d_f;
                CUDA_CHECK(cudaMalloc(&d_o, m * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_f, m * sizeof(int)));
                A::find(t, d_k, d_o, d_f, m);
                std::vector<int> f = dev_download(d_f, m), o = dev_download(d_o, m);
                const bool live = set == &w.final_live;
                long bad = 0;
                for (int i = 0; i < m; i++)
                    if ((f[i] != 0) != live || (live && o[i] != val_of((*set)[i]))) bad++;
                if (bad) {
                    std::fprintf(stderr, "  final state: %ld %s keys wrong\n", bad,
                                 live ? "live" : "erased/absent");
                    ok = false;
                }
                CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_o)); CUDA_CHECK(cudaFree(d_f));
            }
        }
        A::destroy(t);
    }

    const float med = mix_median(ms);
    std::printf("  %10.3f ms  %10.1f Mops/s   %s   (find %ld, insert %ld, erase %ld; results "
                "appended to %s)\n\n", med, n / med / 1e3, ok ? "ok" : "FAIL", w.n_find,
                w.n_insert, w.n_erase, cfg.csv);
    mix_csv_row(cfg, prop.name, A::name(), sms ? sms : prop.multiProcessorCount, med, ok);

    CUDA_CHECK(cudaFree(d_pk)); CUDA_CHECK(cudaFree(d_pv)); CUDA_CHECK(cudaFree(d_op));
    CUDA_CHECK(cudaFree(d_key)); CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_res)); CUDA_CHECK(cudaFree(d_out));
    return ok ? 0 : 1;
}
