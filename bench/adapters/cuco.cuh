#pragma once
#include <cuco/dynamic_map.cuh>
#include <cuda/std/iterator>
#include <thrust/execution_policy.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>

struct MakePair {
    const int* k;
    const int* v;
    __device__ cuco::pair<int, int> operator()(int i) const { return {k[i], v[i]}; }
};
inline auto cuco_pairs(const int* k, const int* v) {
    return cuda::make_transform_iterator(cuda::counting_iterator<int>(0), MakePair{k, v});
}

inline void cuco_found(const int* out, int* found, int n) {
    thrust::transform(thrust::cuda::par_nosync, out, out + n, found,
                      [] __device__(int v) { return v != -1 ? 1 : 0; });
}

#ifndef CUCO_START_DIV
#define CUCO_START_DIV 1
#endif

struct CucoDynamic {
    using map_t   = cuco::dynamic_map<int, int>;
    using table_t = map_t*;               // dynamic_map is not copyable
    static const char* name() { return "cuco_dynamic_map"; }

    static table_t create(int n) {
        size_t cap = (size_t)2 * n / CUCO_START_DIV;
        return new map_t{cap > 0 ? cap : 1, cuco::empty_key{-1}, cuco::empty_value{-1},
                         cuco::erased_key{-2}};
    }
    static void destroy(table_t& t) { delete t; t = nullptr; }

    // upsert, like the other tables; synchronous (it sizes submaps on the host)
    static void insert(table_t& t, const int* k, const int* v, int n) {
        auto pairs = cuco_pairs(k, v);
        t->insert_or_assign(pairs, pairs + n);
    }
    static void find(table_t& t, const int* k, int* out, int* found, int n) {
        t->find_async(k, k + n, out);    // writes -1 (empty_value) for a missing key
        cuco_found(out, found, n);
    }
    static void erase(table_t& t, const int* k, int n) { t->erase_async(k, k + n); }
    static void insert_new(table_t& t, const int* k, const int* v, int n) {
        auto pairs = cuco_pairs(k, v);
        t->insert(pairs, pairs + n);
    }
};
