// Mixed-operation benchmark for lock_based/chain_hashtable.cuh: finds, inserts and erases
// run concurrently in one kernel per batch (see bench/mix_workload.hpp for the workload).
//
//   ./mix_lock_based [--prefill P] [--n N] [--batch B] [--mix F,I,E] [--hit PCT]
//                    [--reps R] [--seed S] [--csv FILE] [--sms K]
#include <cassert>
#include "../lock_based/chain_hashtable.cuh"
#include "bench_common.cuh"
#include "mix_workload.hpp"

// One thread per operation. res[i]: find -> found, insert -> key was new, erase -> erased.
// out[i] receives the value of a find hit.
__global__ void mixed_kernel(GpuLHashTable t, const int* op, const int* k, const int* v,
                             int* res, int* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int o = op[i];
        bool r;
        if (o == OP_FIND)        r = find(t, k[i], &out[i]);
        else if (o == OP_INSERT) r = insert(t, k[i], v[i]);
        else                     r = erase(t, k[i]);
        res[i] = r;
        // size counter, aggregated per warp; outside the branches so lanes are reconverged
        warp_count(t.size, o == OP_INSERT && r, +1);
        warp_count(t.size, o == OP_ERASE && r, -1);
    }
}

static void destroy(GpuLHashTable& t) {
    cudaFree(t.locks); cudaFree(t.heads); cudaFree(t.keys); cudaFree(t.vals);
    cudaFree(t.next);  cudaFree(t.pool_top); cudaFree(t.size);
}

// Sized for every key the run can hold (pre-fill + all inserts; erased nodes are not
// reused), one bucket per key and one lock per bucket as in bench_lock_based.cu, so the
// table never resizes during the timed part.
static GpuLHashTable create(long keys) {
    int nb = 1;
    while (nb < keys) nb <<= 1;
    return make_table(nb, nb, (int)keys);
}

int main(int argc, char** argv) {
    MixConfig cfg = parse_mix_args(argc, argv, false);
    const int sms = cfg.sms > 0 ? limit_sms(cfg.sms) : 0;   // before any other CUDA call
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const char* name = "lock_chain";
    char units[64];
    std::snprintf(units, sizeof units, "SMs = %d of %d", sms ? sms : prop.multiProcessorCount,
                  prop.multiProcessorCount);
    mix_print_header(cfg, name, prop.name, units);

    Workload w = make_workload(cfg);
    const int n = cfg.n, P = cfg.prefill;
    const long capacity = (long)P + w.n_insert;

    int* d_pk  = dev_upload(w.prefill_keys);
    int* d_pv  = dev_upload(w.prefill_vals);
    int* d_op  = dev_upload(w.op);
    int* d_key = dev_upload(w.key);
    int* d_val = dev_upload(w.val);
    int *d_res, *d_out;
    CUDA_CHECK(cudaMalloc(&d_res, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));

    GpuTimer timer;
    std::vector<float> ms;
    bool ok = true;
    for (int r = -1; r < cfg.reps; r++) {          // r = -1: warm-up, not reported
        GpuLHashTable t = create(capacity);
        if (P) table_insert(t, d_pk, d_pv, P);
        CUDA_CHECK(cudaDeviceSynchronize());

        timer.start();
        for (int s = 0; s < n; s += cfg.batch) {
            const int b = std::min(cfg.batch, n - s);
            mixed_kernel<<<(b + 255) / 256, 256>>>(t, d_op + s, d_key + s, d_val + s,
                                                   d_res + s, d_out + s, b);
        }
        float t_ms = timer.stop();
        if (r >= 0) ms.push_back(t_ms);

        if (r == 0) {   // check the first timed run
            ok = check_ops(w, dev_download(d_res, n), dev_download(d_out, n));
            int size = 0, top = 0;
            CUDA_CHECK(cudaMemcpy(&size, t.size, sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&top, t.pool_top, sizeof(int), cudaMemcpyDeviceToHost));
            if (size != (long)w.final_live.size() || top > capacity) {
                std::fprintf(stderr, "  size %d (expected %zu), pool %d of %ld\n", size,
                             w.final_live.size(), top, capacity);
                ok = false;
            }
            // final state: every live key found with its value, every dead key absent
            for (const std::vector<int>* set : {&w.final_live, &w.final_dead}) {
                const int m = (int)set->size();
                if (!m) continue;
                int* d_k = dev_upload(*set);
                int *d_o, *d_f;
                CUDA_CHECK(cudaMalloc(&d_o, m * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_f, m * sizeof(int)));
                find_kernel<<<(m + 255) / 256, 256>>>(t, d_k, d_o, d_f, m);
                std::vector<int> f = dev_download(d_f, m), o = dev_download(d_o, m);
                const bool live = set == &w.final_live;
                long bad = 0;
                for (int i = 0; i < m; i++)
                    if (f[i] != (int)live || (live && o[i] != val_of((*set)[i]))) bad++;
                if (bad) {
                    std::fprintf(stderr, "  final state: %ld %s keys wrong\n", bad,
                                 live ? "live" : "erased/absent");
                    ok = false;
                }
                cudaFree(d_k); cudaFree(d_o); cudaFree(d_f);
            }
        }
        destroy(t);
    }

    const float med = mix_median(ms);
    std::printf("  %10.3f ms  %10.1f Mops/s   %s   (find %ld, insert %ld, erase %ld; results "
                "appended to %s)\n\n", med, n / med / 1e3, ok ? "ok" : "FAIL", w.n_find,
                w.n_insert, w.n_erase, cfg.csv);
    mix_csv_row(cfg, prop.name, name, sms ? sms : prop.multiProcessorCount, med, ok);

    cudaFree(d_pk); cudaFree(d_pv); cudaFree(d_op); cudaFree(d_key); cudaFree(d_val);
    cudaFree(d_res); cudaFree(d_out);
    return ok ? 0 : 1;
}
