// Probe and retry counters for the probe-count build (compile with -DCOUNT_PROBES; the
// Makefile builds ./probe_X from bench/bench_X.cu that way and `make probes` runs them).
//
//   probe: one read of the table's probe unit from memory (a slot, a window of slots, a
//          bucket, or a chain node: each table names its unit in PROBE_UNIT)
//   retry: one failed attempt that has to be repeated (a failed CAS, a failed try_lock)
//
// An operation counts into locals and adds them to the global counters once at its end.
// Without COUNT_PROBES every macro is empty, so the timed benchmarks are unchanged.
//
//   PROBE_DECL;              at the top of an operation
//   PROBE(n);                n probe-unit reads
//   RETRY();                 one failed attempt that is repeated
//   PROBE_COMMIT(leader);    at the end; in a tile operation only one lane (leader) adds
#pragma once
#include <cuda_runtime.h>

#ifdef COUNT_PROBES
__device__ unsigned long long g_probes;
__device__ unsigned long long g_retries;

#define PROBE_DECL unsigned long long probe_n_ = 0, retry_n_ = 0
#define PROBE(n) (probe_n_ += (n))
#define RETRY() (retry_n_ += 1)
#define PROBE_COMMIT(leader)                                        \
    do {                                                            \
        if (leader) {                                               \
            if (probe_n_) atomicAdd(&g_probes, probe_n_);           \
            if (retry_n_) atomicAdd(&g_retries, retry_n_);          \
        }                                                           \
    } while (0)

inline void probes_reset() {
    const unsigned long long zero = 0;
    cudaMemcpyToSymbol(g_probes, &zero, sizeof zero);
    cudaMemcpyToSymbol(g_retries, &zero, sizeof zero);
}

// totals since probes_reset(); waits for earlier kernels
inline void probes_read(unsigned long long* probes, unsigned long long* retries) {
    cudaDeviceSynchronize();
    cudaMemcpyFromSymbol(probes, g_probes, sizeof *probes);
    cudaMemcpyFromSymbol(retries, g_retries, sizeof *retries);
}
#else
#define PROBE_DECL do {} while (0)
#define PROBE(n) ((void)0)
#define RETRY() ((void)0)
#define PROBE_COMMIT(leader) do {} while (0)
#endif

#define PROBE_STR_(x) #x
#define PROBE_STR(x) PROBE_STR_(x)
