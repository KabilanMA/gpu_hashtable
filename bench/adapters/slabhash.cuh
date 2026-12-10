#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "slab_hash.cuh"   // third_party/SlabHash/src (include paths: Makefile; this file
                           // is named slabhash.cuh so the quoted include is not itself)

#ifndef SLAB_EXPECTED_CHAIN
#define SLAB_EXPECTED_CHAIN 0.6
#endif
#ifndef SLAB_SEED
#define SLAB_SEED 1
#endif

using SlabCtx = GpuSlabHashContext<uint32_t, uint32_t, SlabHashTypeT::ConcurrentMap>;
static constexpr uint32_t SLAB_BLOCK = 128;   // SlabHash's BLOCKSIZE_

// ------------------------------------------------------------------ kernels

__global__ void slab_insert_kernel(const int* keys, const int* vals, int n, SlabCtx slab) {
    uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    uint32_t lane = threadIdx.x & 0x1F;
    if ((tid - lane) >= (uint32_t)n) return;   // whole warps only (full-mask ballots)

    AllocatorContextT alloc(slab.getAllocatorContext());
    alloc.initAllocator(tid, lane);

    uint32_t key = 0, val = 0, bucket = 0;
    bool todo = false;
    if (tid < (uint32_t)n) {
        key = (uint32_t)keys[tid];
        val = (uint32_t)vals[tid];
        bucket = slab.computeBucket(key);
        todo = true;
    }
#ifdef SLAB_INSERT_DUP
    slab.insertPair(todo, lane, key, val, bucket, alloc);
#else
    slab.insertPairUnique(todo, lane, key, val, bucket, alloc);
#endif
}

__global__ void slab_find_kernel(const int* keys, int* out, int* found, int n, SlabCtx slab) {
    uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    uint32_t lane = threadIdx.x & 0x1F;
    if ((tid - lane) >= (uint32_t)n) return;

    uint32_t key = 0, val = SEARCH_NOT_FOUND, bucket = 0;
    bool todo = false;
    if (tid < (uint32_t)n) {
        key = (uint32_t)keys[tid];
        bucket = slab.computeBucket(key);
        todo = true;
    }
    slab.searchKey(todo, lane, key, val, bucket);
    if (tid < (uint32_t)n) {
        out[tid] = (int)val;
        found[tid] = val != SEARCH_NOT_FOUND;
    }
}

__global__ void slab_erase_kernel(const int* keys, int n, SlabCtx slab) {
    uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    uint32_t lane = threadIdx.x & 0x1F;
    if ((tid - lane) >= (uint32_t)n) return;

    uint32_t key = 0, bucket = 0;
    bool todo = false;
    if (tid < (uint32_t)n) {
        key = (uint32_t)keys[tid];
        bucket = slab.computeBucket(key);
        todo = true;
    }
    slab.deleteKey(todo, lane, key, bucket);
}

// op[i]: 0 find, 1 insert, 2 erase (mix_workload.hpp). res[i]: find -> found,
// insert -> key was new, erase -> key was erased; out[i]: value of a found key.
__global__ void slab_mixed_kernel(const int* op, const int* keys, const int* vals, int* res,
                                  int* out, int n, SlabCtx slab) {
    uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    uint32_t lane = threadIdx.x & 0x1F;
    if ((tid - lane) >= (uint32_t)n) return;

    AllocatorContextT alloc(slab.getAllocatorContext());
    alloc.initAllocator(tid, lane);

    int o = -1;
    uint32_t key = 0, val = 0, bucket = 0;
    if (tid < (uint32_t)n) {
        o = op[tid];
        key = (uint32_t)keys[tid];
        val = (uint32_t)vals[tid];
        bucket = slab.computeBucket(key);
    }
    bool to_insert = o == 1, to_erase = o == 2, to_find = o == 0;
#ifdef SLAB_INSERT_DUP
    slab.insertPair(to_insert, lane, key, val, bucket, alloc);
    const bool inserted = o == 1;
#else
    const bool inserted = slab.insertPairUnique(to_insert, lane, key, val, bucket, alloc);
#endif
    const bool erased = slab.deleteKey(to_erase, lane, key, bucket);
    uint32_t got = SEARCH_NOT_FOUND;
    slab.searchKey(to_find, lane, key, got, bucket);

    if (tid < (uint32_t)n) {
        if (o == 0) {
            res[tid] = got != SEARCH_NOT_FOUND;
            if (got != SEARCH_NOT_FOUND) out[tid] = (int)got;
        } else {
            res[tid] = o == 1 ? inserted : erased;
        }
    }
}

// ------------------------------------------------------------------ adapter

struct SlabHashTable {
    DynamicAllocatorT* alloc = nullptr;
    int8_t* d_table = nullptr;
    uint32_t num_buckets = 0;
    SlabCtx ctx;
};

struct SlabHash {
    using table_t = SlabHashTable;
    static const char* name() {
#ifdef SLAB_INSERT_DUP
        return "slab_hash_dup";
#else
        return "slab_hash";
#endif
    }

    static table_t create(int n) {
        table_t t;
        const double per_bucket = SLAB_EXPECTED_CHAIN * ConcurrentMapT<uint32_t, uint32_t>::
                                                            SlabTypeT::NUM_ELEMENTS_PER_SLAB;
        t.num_buckets = (uint32_t)std::max(1.0, std::ceil((n > 0 ? n : 1) / per_bucket));
        t.alloc = new DynamicAllocatorT();

        // as in GpuSlabHash's constructor (cmap_class.cuh)
        const size_t unit = SlabCtx::getSlabUnitSize();   // 128 bytes
        CHECK_CUDA_ERROR(cudaMalloc((void**)&t.d_table, unit * t.num_buckets));
        CHECK_CUDA_ERROR(cudaMemset(t.d_table, 0xFF, unit * t.num_buckets));
        std::mt19937 rng(SLAB_SEED);
        uint32_t hx = rng() % SlabCtx::PRIME_DIVISOR_;
        if (hx < 1) hx = 1;
        uint32_t hy = rng() % SlabCtx::PRIME_DIVISOR_;
        t.ctx.initParameters(t.num_buckets, hx, hy, t.d_table, t.alloc->getContextPtr());
        return t;
    }
    static void destroy(table_t& t) {
        CHECK_CUDA_ERROR(cudaFree(t.d_table));
        delete t.alloc;
        t = table_t{};
    }

    static unsigned blocks(int n) { return (unsigned)((n + SLAB_BLOCK - 1) / SLAB_BLOCK); }

    static void insert(table_t& t, const int* k, const int* v, int n) {
        if (n > 0) slab_insert_kernel<<<blocks(n), SLAB_BLOCK>>>(k, v, n, t.ctx);
    }
    static void find(table_t& t, const int* k, int* out, int* found, int n) {
        if (n > 0) slab_find_kernel<<<blocks(n), SLAB_BLOCK>>>(k, out, found, n, t.ctx);
    }
    static void erase(table_t& t, const int* k, int n) {
        if (n > 0) slab_erase_kernel<<<blocks(n), SLAB_BLOCK>>>(k, n, t.ctx);
    }

    // mixed benchmark: all ops of a batch in one kernel
    static void mixed(table_t& t, const int* op, const int* k, const int* v, int* res,
                      int* out, int n) {
        if (n > 0) slab_mixed_kernel<<<blocks(n), SLAB_BLOCK>>>(op, k, v, res, out, n, t.ctx);
    }
    // pairs stored, counted by SlabHash's bucket_count_kernel (untimed)
    static long size(table_t& t) {
        const uint32_t nb = t.num_buckets;
        uint32_t *d_pairs, *d_slabs;
        CHECK_CUDA_ERROR(cudaMalloc(&d_pairs, nb * sizeof(uint32_t)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_slabs, nb * sizeof(uint32_t)));
        CHECK_CUDA_ERROR(cudaMemset(d_pairs, 0, nb * sizeof(uint32_t)));
        bucket_count_kernel<uint32_t, uint32_t>
            <<<(unsigned)(((size_t)nb * 32 + SLAB_BLOCK - 1) / SLAB_BLOCK), SLAB_BLOCK>>>(
                t.ctx, d_pairs, d_slabs, nb);
        std::vector<uint32_t> h(nb);
        CHECK_CUDA_ERROR(cudaMemcpy(h.data(), d_pairs, nb * sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR(cudaFree(d_pairs));
        CHECK_CUDA_ERROR(cudaFree(d_slabs));
        long s = 0;
        for (uint32_t c : h) s += c;
        return s;
    }
};
