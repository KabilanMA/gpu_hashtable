// Adapter for lock_free/bc_warp.cuh (bucketed cuckoo hashing, one tile of kBucket threads
// per operation), used by bench/bench_bc_warp.cu. See
// bench/bench_common.cuh for the adapter interface.
#pragma once
#include <cstdio>
#include "../../lock_free/bc_warp.cuh"

// Initial capacity = nextpow2(n / MAX_LOAD) / START_DIV. Above 1, the table starts small
// and table_insert() grows it.
#ifndef START_DIV
#define START_DIV 1
#endif

// Benchmarked on insert and find only: no erase test (no erase() below), and not in the
// mixed benchmark (no bench/mix_bc_warp.cu): a pair carried along a cuckoo
// chain is in no bucket for a moment, so a find running in the same kernel as an insert
// can miss it.

struct BucketedCuckooWarp {
    using table_t = GpuBCHashTable;
    static const char* name() { return "bcht_warp_lf"; }

    // smallest power of two with n keys at load factor <= MAX_LOAD (BC_MAX_LOAD, 0.8)
    static table_t create(int n) {
        long long cap = 1;
        while (cap * MAX_LOAD < (n > 0 ? n : 1)) cap <<= 1;
        cap = cap / START_DIV > 0 ? cap / START_DIV : 1;
        return make_table((int)cap);
    }
    static void destroy(table_t& t) {
        const int f = table_failed(t);
        if (f) std::fprintf(stderr, "  warning: %d pairs dropped by cuckoo chain failures\n", f);
        free_table(t);
    }
    static void insert(table_t& t, const int* k, const int* v, int n) {
        table_insert(t, k, v, n);
    }
    static void find(table_t& t, const int* k, int* out, int* found, int n) {
        find_kernel<<<(n + 255) / 256, 256>>>(t, k, out, found, n);
    }
    // No erase(): the cuckoo table is benchmarked on insert and find only (the erase test
    // is skipped; erase_kernel still exists in lock_free/bc_warp.cuh).

};
