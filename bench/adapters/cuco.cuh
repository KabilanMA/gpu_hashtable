// Adapter for NVIDIA cuCollections cuco::dynamic_map. Used by bench/bench_cuco_dynamic.cu
// and bench/mix_cuco_dynamic.cu (compile with the cuco include flags; the Makefile adds
// them to every .cu file).
//
// cuco has no kernel that runs finds, inserts and erases together, so this adapter has
// no mixed(): the mixed benchmark runs each batch as three phases (find, insert, erase
// kernels). Its keys are disjoint within a batch, so the results are the same.
//
// insert_new(): insert of keys known to be absent, used by the mixed benchmark (whose
// inserts are all fresh keys). It calls insert(), not insert_or_assign(): in this cuco
// version (0a08371) insert_or_assign() never returns once the map has erased slots. Its
// probe treats an erased slot as available, but attempt_insert_or_assign() only CASes
// from the empty key, and the cooperative-group loop then retries the same bucket forever
// (static_map_ref.inl, insert_or_assign; dynamic_map's submaps are static_maps).
// insert() handles erased slots correctly.
#pragma once
#include <cuco/dynamic_map.cuh>
#include <cuda/std/iterator>
#include <thrust/execution_policy.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>

// pairs (k[i], v[i]) without a copy
struct MakePair {
    const int* k;
    const int* v;
    __device__ cuco::pair<int, int> operator()(int i) const { return {k[i], v[i]}; }
};
inline auto cuco_pairs(const int* k, const int* v) {
    return cuda::make_transform_iterator(cuda::counting_iterator<int>(0), MakePair{k, v});
}

// found[i] = (out[i] != empty value -1). par_nosync: no host sync after the kernel
// (thrust::device would add one to every call, e.g. to every batch of the mixed benchmark)
inline void cuco_found(const int* out, int* found, int n) {
    thrust::transform(thrust::cuda::par_nosync, out, out + n, found,
                      [] __device__(int v) { return v != -1 ? 1 : 0; });
}

// A dynamic_map is a list of static_map "submaps": when an insert batch would push the
// current submap past its maximum load factor (0.6), a new submap with twice the
// capacity is added. Finds and erases search every submap.
//
// Initial capacity = 2n / CUCO_START_DIV slots (keys are in [0, 2^31), so negative values
// are free for the sentinels). With 1 the map never grows while holding n keys; above 1
// it starts small and insert() adds submaps.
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
