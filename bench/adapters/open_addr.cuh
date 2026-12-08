// Adapter for lock_free/open_addressing_thread.cuh (lock-free linear probing, one thread
// per operation), used by bench/bench_open_addr.cu and bench/mix_open_addr.cu. See
// bench/bench_common.cuh for the adapter interface; mixed() and size() are for the mixed
// benchmark (mix_common.cuh).
#pragma once
#include "../../lock_free/open_addressing_thread.cuh"
#include "../mix_workload.hpp"

// One thread per operation. res[i]: find -> found, insert -> key was new, erase -> erased.
__global__ void open_addr_mixed_kernel(GpuLFTHashTable t, const int* op, const int* k,
                                       const int* v, int* res, int* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int o = op[i];
        bool r, claimed = false;
        if (o == OP_FIND)        r = find(t, k[i], &out[i]);
        else if (o == OP_INSERT) r = insert(t, k[i], v[i], &claimed);
        else                     r = erase(t, k[i]);
        res[i] = r;
        // counters, aggregated per warp; outside the branches so lanes are reconverged
        warp_count(t.size, o == OP_INSERT && r, +1);
        warp_count(t.size, o == OP_ERASE && r, -1);
        warp_count(t.used, claimed, +1);
    }
}

struct OpenAddr {
    using table_t = GpuLFTHashTable;
    static const char* name() { return "open_addr_lf"; }

    // smallest power of two >= 2n slots, so n keys stay at load factor <= MAX_LOAD (0.5)
    // and table_insert() never has to resize while holding n keys
    static table_t create(int n) {
        long cap = 2;
        while (cap * MAX_LOAD < (n > 0 ? n : 1)) cap <<= 1;
        return make_table((int)cap);
    }
    static void destroy(table_t& t) { free_table(t); }
    static void insert(table_t& t, const int* k, const int* v, int n) {
        table_insert(t, k, v, n);
    }
    static void find(table_t& t, const int* k, int* out, int* found, int n) {
        find_kernel<<<(n + 255) / 256, 256>>>(t, k, out, found, n);
    }
    static void erase(table_t& t, const int* k, int n) {
        erase_kernel<<<(n + 255) / 256, 256>>>(t, k, nullptr, n);
    }

    // mixed benchmark: all ops of a batch in one kernel (no resize inside a batch, so the
    // driver creates the table for every key the run can hold)
    static void mixed(table_t& t, const int* op, const int* k, const int* v, int* res,
                      int* out, int n) {
        open_addr_mixed_kernel<<<(n + 255) / 256, 256>>>(t, op, k, v, res, out, n);
    }
    static long size(table_t& t) {
        int s = 0;
        cudaMemcpy(&s, t.size, sizeof(int), cudaMemcpyDeviceToHost);
        return s;
    }
};
