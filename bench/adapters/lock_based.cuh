// Adapter for lock_based/chain_hashtable.cuh (bucket locks + chaining), used by
// bench/bench_lock_based.cu and bench/mix_lock_based.cu. See bench/bench_common.cuh for
// the adapter interface; mixed() and size() are for the mixed benchmark (mix_common.cuh).
#pragma once
#include <cassert>
#include "../../lock_based/chain_hashtable.cuh"
#include "../mix_workload.hpp"

// Initial bucket count = nextpow2(n) / START_DIV. Above 1, the table starts small and
// table_insert() grows it (StripedHashSet resize). L stays at the initial bucket count.
#ifndef START_DIV
#define START_DIV 1
#endif

// One thread per operation. res[i]: find -> found, insert -> key was new, erase -> erased.
__global__ void lock_chain_mixed_kernel(GpuLHashTable t, const int* op, const int* k,
                                        const int* v, int* res, int* out, int n) {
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

struct LockChain {
    using table_t = GpuLHashTable;
    static const char* name() { return "lock_chain"; }

    // about one bucket per key (load factor <= 1), pool of exactly n nodes
    static table_t create(int n) {
        int nb = 1;
        while (nb < n) nb <<= 1;
        nb = nb / START_DIV > 0 ? nb / START_DIV : 1;
        return make_table(nb, nb, n > 0 ? n : 1);   // L = initial bucket count, as in the book
    }
    static void destroy(table_t& t) {
        cudaFree(t.locks); cudaFree(t.heads);
        cudaFree(t.keys);  cudaFree(t.vals);
        cudaFree(t.next);  cudaFree(t.pool_top);
        cudaFree(t.size);
    }
    static void insert(table_t& t, const int* k, const int* v, int n) {
        table_insert(t, k, v, n);
    }
    static void find(table_t& t, const int* k, int* out, int* found, int n) {
        find_kernel<<<(n + 255) / 256, 256>>>(t, k, out, found, n);
    }
    static void erase(table_t& t, const int* k, int n) {
        erase_kernel<<<(n + 255) / 256, 256>>>(t, k, nullptr, n);
    }

    // mixed benchmark: all ops of a batch in one kernel
    static void mixed(table_t& t, const int* op, const int* k, const int* v, int* res,
                      int* out, int n) {
        lock_chain_mixed_kernel<<<(n + 255) / 256, 256>>>(t, op, k, v, res, out, n);
    }
    static long size(table_t& t) {
        int s = 0;
        cudaMemcpy(&s, t.size, sizeof(int), cudaMemcpyDeviceToHost);
        return s;
    }
};
