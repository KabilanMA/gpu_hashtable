// Benchmark for lock_free/open_addressing_warp.cuh (lock-free linear probing, one tile of
// OA_TILE threads per operation). Build with -DOA_TILE=8 etc. to change the tile size.
#include "../lock_free/open_addressing_warp.cuh"
#include "bench_common.cuh"

// Initial capacity = nextpow2(n / MAX_LOAD) / START_DIV. Above 1, the table starts small
// and table_insert() grows it.
#ifndef START_DIV
#define START_DIV 1
#endif

struct LockFreeOpenAddressingWarp {
    using table_t = GpuLFWHashTable;
    static const char* name() { return "lock_free_open_address_warp"; }

    // load factor <= MAX_LOAD after inserting n keys
    static table_t create(int n) {
        long long cap = 1;
        while (cap * MAX_LOAD < n) cap <<= 1;
        cap = cap / START_DIV > 0 ? cap / START_DIV : 1;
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
};

int main(int argc, char** argv) {
    run_benchmark<LockFreeOpenAddressingWarp>(parse_args(argc, argv));
    return 0;
}
