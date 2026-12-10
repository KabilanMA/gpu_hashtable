#pragma once
#include <cassert>
#include "../../lock_based/chain_hashtable.cuh"
#include "../mix_workload.hpp"

#ifndef START_DIV
#define START_DIV 1
#endif

__global__ void lock_chain_mixed_kernel(GpuLHashTable t, const int* op, const int* k,
                                        const int* v, int* res, int* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int o = op[i];
        bool r;
        if (o == OP_FIND)        r = find(t, k[i], &out[i]);
        else if (o == OP_INSERT) r = insert(t, k[i], v[i]);
        else                     r = erase(t, k[i]);
        res[i] = r;
        warp_count(t.size, o == OP_INSERT && r, +1);
        warp_count(t.size, o == OP_ERASE && r, -1);
    }
}

struct LockChain {
    using table_t = GpuLHashTable;
    static const char* name() { return "lock_chain"; }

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
