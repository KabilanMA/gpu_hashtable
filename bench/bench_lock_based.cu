// Benchmark for lock_based/chain_hashtable.cuh (bucket locks + chaining).
#include "../lock_based/chain_hashtable.cuh"
#include "bench_common.cuh"

// Initial bucket count = nextpow2(n) / START_DIV. Above 1, the table starts small and
// table_insert() grows it (StripedHashSet resize). L stays at the initial bucket count.
#ifndef START_DIV
#define START_DIV 1
#endif

struct LockChain {
    using table_t = GpuLHashTable;
    static const char* name() { return "lock_chain"; }

    // about one bucket per key (load factor <= 1), pool of exactly n nodes
    static table_t create(int n) {
        int nb = 1;
        while (nb < n) nb <<= 1;
        nb = nb / START_DIV > 0 ? nb / START_DIV : 1;
        return make_table(nb, nb, n);   // L = initial bucket count, as in the book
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
};

int main(int argc, char** argv) {
    run_benchmark<LockChain>(parse_args(argc, argv));
    return 0;
}
