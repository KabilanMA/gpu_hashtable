#pragma once
#include <cstdio>
#include "../../lock_free/bc_warp.cuh"

#ifndef START_DIV
#define START_DIV 1
#endif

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

};
