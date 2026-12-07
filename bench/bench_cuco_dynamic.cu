// Benchmark for cuco::dynamic_map (NVIDIA cuCollections). A dynamic_map is a list of
// static_map "submaps": when an insert batch would push the current submap past its
// maximum load factor (0.6), a new submap with twice the capacity is added. Finds and
// erases search every submap, so they slow down as the map grows.
#include <cuco/dynamic_map.cuh>
#include <cuda/std/iterator>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include "bench_common.cuh"

// Initial capacity = 2n / START_DIV slots, as in bench_lock_based.cu. With 1 the map
// never grows during the benchmark (same capacity as bench_cuco.cu); above 1 it starts
// small and insert() adds submaps.
#ifndef START_DIV
#define START_DIV 1
#endif

struct CucoDynamic {
    // keys are in [0, 2^31), so negative values are free for sentinels
    using map_t   = cuco::dynamic_map<int, int>;
    using table_t = map_t*;               // dynamic_map is not copyable
    static const char* name() { return "cuco_dynamic_map"; }

    static table_t create(int n) {
        size_t cap = (size_t)2 * n / START_DIV;
        return new map_t{cap > 0 ? cap : 1, cuco::empty_key{-1}, cuco::empty_value{-1},
                         cuco::erased_key{-2}};
    }
    static void destroy(table_t& t) { delete t; t = nullptr; }

    // upsert, like the other tables; synchronous (it sizes submaps on the host)
    static void insert(table_t& t, const int* k, const int* v, int n) {
        auto pairs = cuda::make_transform_iterator(
            cuda::counting_iterator<int>(0),
            cuda::proclaim_return_type<cuco::pair<int, int>>(
                [k, v] __device__(int i) { return cuco::pair<int, int>{k[i], v[i]}; }));
        t->insert_or_assign(pairs, pairs + n);
    }
    static void find(table_t& t, const int* k, int* out, int* found, int n) {
        t->find_async(k, k + n, out);    // writes -1 (empty_value) for a missing key
        thrust::transform(thrust::device, out, out + n, found,
                          [] __device__(int v) { return v != -1 ? 1 : 0; });
    }
    static void erase(table_t& t, const int* k, int n) { t->erase_async(k, k + n); }
};

int main(int argc, char** argv) {
    run_benchmark<CucoDynamic>(parse_args(argc, argv));
    return 0;
}
