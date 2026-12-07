// Benchmark for cuco::static_map (NVIDIA cuCollections, lock-free open addressing).
#include <cuco/static_map.cuh>
#include <cuda/std/iterator>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include "bench_common.cuh"

struct Cuco {
    // keys are in [0, 2^31), so negative values are free for sentinels
    using map_t   = cuco::static_map<int, int>;
    using table_t = map_t*;               // static_map is not copyable
    static const char* name() { return "cuco_static_map"; }

    static table_t create(int n) {        // 2n slots = load factor 0.5
        return new map_t{(size_t)2 * n, cuco::empty_key{-1}, cuco::empty_value{-1},
                         cuco::erased_key{-2}};
    }
    static void destroy(table_t& t) { delete t; t = nullptr; }

    static void insert(table_t& t, const int* k, const int* v, int n) {
        auto pairs = cuda::make_transform_iterator(
            cuda::counting_iterator<int>(0),
            cuda::proclaim_return_type<cuco::pair<int, int>>(
                [k, v] __device__(int i) { return cuco::pair<int, int>{k[i], v[i]}; }));
        t->insert_or_assign_async(pairs, pairs + n);   // upsert, like the other tables
    }
    static void find(table_t& t, const int* k, int* out, int* found, int n) {
        t->find_async(k, k + n, out);    // writes -1 (empty_value) for a missing key
        thrust::transform(thrust::device, out, out + n, found,
                          [] __device__(int v) { return v != -1 ? 1 : 0; });
    }
    static void erase(table_t& t, const int* k, int n) { t->erase_async(k, k + n); }
};

int main(int argc, char** argv) {
    run_benchmark<Cuco>(parse_args(argc, argv));
    return 0;
}