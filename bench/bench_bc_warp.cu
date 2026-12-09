// Benchmark for lock_free/bc_warp.cuh (bucketed cuckoo hashing, one tile of BC_BUCKET
// threads per operation). Build with -DBC_BUCKET=8 or -DBC_MAX_LOAD=0.9 to vary it.
#include "../lock_free/bc_warp.cuh"
#include "bench_common.cuh"

// Initial capacity = nextpow2(n / MAX_LOAD) / START_DIV. Above 1, the table starts small
// and table_insert() grows it.
#ifndef START_DIV
#define START_DIV 1
#endif

struct BucketedCuckooWarp {
    using table_t = GpuBCHashTable;
    static const char* name() { return "lock_free_bucketed_cuckoo_warp"; }

    // load factor <= MAX_LOAD after inserting n keys
    static table_t create(int n) {
        long long cap = 1;
        while (cap * MAX_LOAD < n) cap <<= 1;
        cap = cap / START_DIV > 0 ? cap / START_DIV : 1;
        return make_table((int)cap);
    }
    static void destroy(table_t& t) {
        int f = table_failed(t);
        if (f) std::fprintf(stderr, "  warning: %d pairs dropped by cuckoo chain failures\n", f);
        free_table(t);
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
};

int main(int argc, char** argv) {
    run_benchmark<BucketedCuckooWarp>(parse_args(argc, argv));
    return 0;
}
