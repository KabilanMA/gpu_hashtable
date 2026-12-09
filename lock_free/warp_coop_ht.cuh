// Lock-free, warp-cooperative GPU hash table (vectorized 8-slot bucketed double hashing).
//
// Design highlights:
//   * Packed 64-bit atomic slots: (val << 32) | key, so every insert, upsert, find, and
//     erase is linearizable via a single 64-bit atomicCAS (no locks, no torn reads, and
//     arbitrary 32-bit values including negative numbers are supported).
//   * Monotonic slot state machine (strictly duplicate-free under concurrent insert+erase):
//       EMPTY_SLOT  --(insert CAS)-->  (key, val)  --(erase CAS)-->  ERASED_SLOT
//                                         |  ^
//                                         +--+  (insert_or_assign CAS, same key only)
//     A slot never reverts to EMPTY_SLOT and an ERASED_SLOT is never reused in place for
//     another key. Because slots along any key's deterministic probe chain fill strictly
//     in probe order and never change keys, it is mathematically impossible for two live
//     copies of the same key to coexist under ANY interleaving of concurrent insert,
//     insert_or_assign, erase, and find. Call table_rehash() between kernels to reclaim
//     accumulated tombstones or resize the table.
//   * Vectorized sub-warp cooperative probing (CG = 4 lanes/tile, 2 slots/lane via
//     128-bit ulonglong2 loads -> 8-slot, 64-byte cache-aligned buckets):
//       - One coalesced 128-bit vector load per lane fetches all 8 slots (64 bytes =
//         2 contiguous L2 cache sectors) in a single instruction.
//       - Uses half the warps/threads of an 8-lane tile while keeping the high load-factor
//         tolerance (~70-85%) and ~1.05 average probes of 8-slot buckets.
//   * Warp-converged uniform-mask intrinsics:
//       - All 32 lanes of a warp stay converged through the probe loop, passing the
//         compile-time constant FULL_MASK (0xFFFFFFFF) to __ballot_sync and __shfl_sync.
//       - Eliminates nvcc's per-ballot REDUX.OR + R2UR + BRA.DIV synchronization dance
//         that occurs when passing non-uniform per-tile masks.
//   * Prime-sized bucket table with Lemire fast-range (__umulhi) + double hashing:
//       - Zero integer divisions/modulos; guaranteed full-table permutation for every key
//         (step in [1, num_buckets - 1] is always coprime to prime num_buckets).
//       - Eliminates primary clustering so the table runs cleanly at 70% load factor
//         (~29% less GPU memory than 50%-load linear probing, keeping working sets L2-hot).
//   * Deferred value loading & cache-streaming I/O:
//       - insert() defers reading vals[idx] until an empty slot is actually claimed by
//         the winning lane, halving memory traffic under duplicate/hot-key contention.
//       - Streaming cache hints (__ldcs / __stcs) on one-shot input/output arrays prevent
//         bulk streams from evicting hot hash-table buckets from L2 cache.
//
// Reserved sentinel keys: EMPTY_KEY = -1 (0xFFFFFFFF), ERASED_KEY = -2 (0xFFFFFFFE).

#pragma once

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace warp_coop {

using u32 = uint32_t;
using u64 = uint64_t;

constexpr int CG             = 4;                    // lanes per cooperative sub-warp tile
constexpr int SLOTS_PER_LANE = 2;                    // 128-bit ulonglong2 load per lane
constexpr int BUCKET_SLOTS   = CG * SLOTS_PER_LANE;  // 8 slots = 64 bytes per bucket
constexpr int BLOCK_SIZE     = 256;                  // 8 warps = 64 cooperative tiles/block

constexpr u32 FULL_MASK   = 0xFFFFFFFFu;
constexpr u32 EMPTY_KEY   = 0xFFFFFFFFu;             // key -1 reserved
constexpr u32 ERASED_KEY  = 0xFFFFFFFEu;             // key -2 reserved
constexpr u64 EMPTY_SLOT  = 0xFFFFFFFFFFFFFFFFULL;
constexpr u64 ERASED_SLOT = (0xFFFFFFFFULL << 32) | (u64)ERASED_KEY;

constexpr double DEFAULT_LOAD_FACTOR = 0.70;         // ~29% less memory than 0.50 tables

template <class T>
using dev_aref = cuda::atomic_ref<T, cuda::thread_scope_device>;

// result of tile_insert() / optional status[] output of insert_kernel()
enum InsertResult : int {
    INSERT_FULL    = -1,  // table full (live + tombstones): key NOT inserted (t.overflow set)
    INSERT_EXISTS  =  0,  // key already existed (unchanged by insert)
    INSERT_UPDATED =  0,  // key already existed (value overwritten by insert_or_assign)
    INSERT_NEW     =  1,  // key was newly inserted
};

struct Table {
    ulonglong2* buckets;      // [num_buckets * 4] (each bucket = 8 u64 slots = 64B)
    int*        overflow;     // [1] set to 1 if any insert wrapped the full table
    u32         num_buckets;  // prime >= 2
};

// ------------------------------------------------------------------ slot & hash helpers

__device__ __forceinline__ u32 key_of(u64 s) { return (u32)s; }
__device__ __forceinline__ int val_of(u64 s) { return (int)(s >> 32); }
__device__ __forceinline__ u64 pack_slot(u32 k, u32 v) { return ((u64)v << 32) | (u64)k; }

// Bijective 32-bit mixer (Chris Wellons' lowbias32: 5 ALU ops, full avalanche).
__device__ __forceinline__ u32 hash32(u32 x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ void probe_init(u32 key, u32 nb, u32& b, u32& step) {
    const u32 h  = hash32(key);
    b            = __umulhi(h, nb);
    const u32 h2 = (h * 0x9e3779b1u) ^ (h >> 15);
    step         = 1u + __umulhi(h2, nb - 1u); // in [1, nb - 1], always coprime to prime nb
}

__device__ __forceinline__ u32 probe_next(u32 b, u32 step, u32 nb) {
    b += step;
    if (b >= nb) b -= nb;
    return b;
}

// Device-coherent relaxed 128-bit load (two device-scope relaxed 64-bit loads for strict
// PTX memory-model soundness under arbitrary concurrent insert/find/erase).
__device__ __forceinline__ ulonglong2 load_pair_coherent(const ulonglong2* addr) {
    const u64* p = reinterpret_cast<const u64*>(addr);
    ulonglong2 r;
    r.x = dev_aref<u64>(*const_cast<u64*>(p)).load(cuda::memory_order_relaxed);
    r.y = dev_aref<u64>(*const_cast<u64*>(p + 1)).load(cuda::memory_order_relaxed);
    return r;
}

// ------------------------------------------------------------------ device-side tile API
// All CG=4 lanes of a cooperative tile must invoke these together with identical
// arguments (except sub_lane). Safe for arbitrary concurrent insert/upsert/find/erase
// when CoherentLoad = true (the default); strictly duplicate-free by monotonic slot state.

template <bool Overwrite = false, bool CoherentLoad = true>
__device__ __forceinline__ InsertResult tile_insert(const Table& t, u32 key, u32 val,
                                                    int sub_lane, int tile_shift, u32 tile_mask) {
    const u64 desired = pack_slot(key, val);
    const u32 nb      = t.num_buckets;
    u32 b, step;
    probe_init(key, nb, b, step);
    const u32 start_b = b;

    while (true) {
        const size_t base2    = (size_t)b * CG;
        const ulonglong2 pair = CoherentLoad ? load_pair_coherent(&t.buckets[base2 + sub_lane])
                                             : t.buckets[base2 + sub_lane];
        const u32 k0 = key_of(pair.x);
        const u32 k1 = key_of(pair.y);

        const bool eq0    = (k0 == key);
        const bool eq1    = (k1 == key);
        const u32 eq_mask = (__ballot_sync(tile_mask, eq0 | eq1) >> tile_shift) & 0xFu;
        if (eq_mask) {
            if constexpr (!Overwrite) return INSERT_EXISTS;
            const int w = __ffs(eq_mask) - 1;
            int done    = 0;
            if (sub_lane == w) {
                u64 expected = eq0 ? pair.x : pair.y;
                u64* sptr    = reinterpret_cast<u64*>(&t.buckets[base2 + w]) + (eq0 ? 0 : 1);
                u64 old      = atomicCAS((unsigned long long*)sptr, expected, desired);
                // Lost only to another upsert of this key: linearize just before it (done).
                done         = (old == expected) || (key_of(old) == key);
            }
            if (__shfl_sync(tile_mask, done, w, CG)) return INSERT_UPDATED;
            // Lost CAS to a concurrent erase of this slot: re-scan bucket b.
            continue;
        }

        const bool em0    = (k0 == EMPTY_KEY);
        const bool em1    = (k1 == EMPTY_KEY);
        const u32 em_mask = (__ballot_sync(tile_mask, em0 | em1) >> tile_shift) & 0xFu;
        if (em_mask) {
            const int w = __ffs(em_mask) - 1;
            int status  = 0; // 1 = inserted, 2 = duplicate, 0 = retry bucket b
            if (sub_lane == w) {
                u64* sptr = reinterpret_cast<u64*>(&t.buckets[base2 + w]) + (em0 ? 0 : 1);
                u64 old   = atomicCAS((unsigned long long*)sptr, EMPTY_SLOT, desired);
                if (old == EMPTY_SLOT) status = 1;
                else if (key_of(old) == key) status = 2;
            }
            status = __shfl_sync(tile_mask, status, w, CG);
            if (status == 1) return INSERT_NEW;
            if (status == 2 && !Overwrite) return INSERT_EXISTS;
            continue;
        }

        b = probe_next(b, step, nb);
        if (b == start_b) {
            if (sub_lane == 0) dev_aref<int>(*t.overflow).store(1, cuda::memory_order_relaxed);
            return INSERT_FULL; // table full
        }
    }
}

template <bool ReadOnly = false>
__device__ __forceinline__ bool tile_find(const Table& t, u32 key, int* out,
                                          int sub_lane, int tile_shift, u32 tile_mask) {
    const u32 nb = t.num_buckets;
    u32 b, step;
    probe_init(key, nb, b, step);
    const u32 start_b = b;

    while (true) {
        const size_t base2    = (size_t)b * CG;
        const ulonglong2 pair = ReadOnly ? __ldg(&t.buckets[base2 + sub_lane])
                                         : load_pair_coherent(&t.buckets[base2 + sub_lane]);
        const u32 k0 = key_of(pair.x);
        const u32 k1 = key_of(pair.y);

        const bool eq0    = (k0 == key);
        const bool eq1    = (k1 == key);
        const u32 eq_mask = (__ballot_sync(tile_mask, eq0 | eq1) >> tile_shift) & 0xFu;
        if (eq_mask) {
            const int w    = __ffs(eq_mask) - 1;
            const int my_v = eq0 ? val_of(pair.x) : val_of(pair.y);
            *out           = __shfl_sync(tile_mask, my_v, w, CG);
            return true;
        }
        const u32 em_mask =
            (__ballot_sync(tile_mask, (k0 == EMPTY_KEY) | (k1 == EMPTY_KEY)) >> tile_shift) & 0xFu;
        if (em_mask) return false;

        b = probe_next(b, step, nb);
        if (b == start_b) return false;
    }
}

template <bool CoherentLoad = true>
__device__ __forceinline__ bool tile_erase(const Table& t, u32 key,
                                           int sub_lane, int tile_shift, u32 tile_mask) {
    const u32 nb = t.num_buckets;
    u32 b, step;
    probe_init(key, nb, b, step);
    const u32 start_b = b;

    while (true) {
        const size_t base2    = (size_t)b * CG;
        const ulonglong2 pair = CoherentLoad ? load_pair_coherent(&t.buckets[base2 + sub_lane])
                                             : t.buckets[base2 + sub_lane];
        const u32 k0 = key_of(pair.x);
        const u32 k1 = key_of(pair.y);

        const bool eq0    = (k0 == key);
        const bool eq1    = (k1 == key);
        const u32 eq_mask = (__ballot_sync(tile_mask, eq0 | eq1) >> tile_shift) & 0xFu;
        if (eq_mask) {
            const int w = __ffs(eq_mask) - 1;
            int status  = 0; // 1 = erased, 2 = already erased, 0 = retry (concurrent overwrite)
            if (sub_lane == w) {
                u64 expected = eq0 ? pair.x : pair.y;
                u64* sptr    = reinterpret_cast<u64*>(&t.buckets[base2 + w]) + (eq0 ? 0 : 1);
                u64 old      = atomicCAS((unsigned long long*)sptr, expected, ERASED_SLOT);
                if (old == expected) status = 1;
                else if (key_of(old) != key) status = 2;
            }
            status = __shfl_sync(tile_mask, status, w, CG);
            if (status == 1) return true;
            if (status == 2) return false;
            continue;
        }
        const u32 em_mask =
            (__ballot_sync(tile_mask, (k0 == EMPTY_KEY) | (k1 == EMPTY_KEY)) >> tile_shift) & 0xFu;
        if (em_mask) return false;

        b = probe_next(b, step, nb);
        if (b == start_b) return false;
    }
}

// ------------------------------------------------------------------ bulk kernels
// All 32 lanes of a warp stay converged through the probe loop, enabling uniform
// FULL_MASK (0xFFFFFFFF) __ballot_sync and __shfl_sync with zero divergence overhead.

template <bool Overwrite, bool WriteStatus = false>
__global__ __launch_bounds__(BLOCK_SIZE)
void insert_kernel(Table t, const int* __restrict__ keys, const int* __restrict__ vals,
                   int n, int* __restrict__ status = nullptr) {
    const int lane32     = threadIdx.x & 31;
    const int sub_lane   = lane32 & (CG - 1);
    const int tile_shift = lane32 & ~(CG - 1);
    const int warp_base  = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 8;
    const int tile_in_w  = lane32 >> 2;
    const int warp_step  = ((gridDim.x * blockDim.x) >> 5) * 8;
    const u32 nb         = t.num_buckets;

    for (int base_idx = warp_base; base_idx < n; base_idx += warp_step) {
        const int idx = base_idx + tile_in_w;
        bool active   = (idx < n);
        u32 key = 0, b = 0, step = 1, start_b = 0;
        ulonglong2 pair{0, 0};
        if (active) {
            key = (u32)__ldcs(&keys[idx]);
            probe_init(key, nb, b, step);
            start_b = b;
            pair    = t.buckets[(size_t)b * CG + sub_lane];
        }

        do {
            const size_t base2 = (size_t)b * CG;
            const u32 k0       = active ? key_of(pair.x) : 0u;
            const u32 k1       = active ? key_of(pair.y) : 0u;

            const bool eq0    = active && (k0 == key);
            const bool eq1    = active && (k1 == key);
            const u32 eq_mask = (__ballot_sync(FULL_MASK, eq0 | eq1) >> tile_shift) & 0xFu;

            const bool em0    = active && (k0 == EMPTY_KEY);
            const bool em1    = active && (k1 == EMPTY_KEY);
            const u32 em_mask = (__ballot_sync(FULL_MASK, em0 | em1) >> tile_shift) & 0xFu;

            // cas_res: 0 = retry, 1 = INSERT_NEW, 2 = INSERT_EXISTS / INSERT_UPDATED
            int cas_res  = 0;
            int cas_lane = 0;

            if (active) {
                if (eq_mask) {
                    if constexpr (!Overwrite) {
                        if constexpr (WriteStatus) {
                            if (sub_lane == 0) __stcs(&status[idx], (int)INSERT_EXISTS);
                        }
                        active = false;
                    } else {
                        cas_lane = __ffs(eq_mask) - 1;
                        if (sub_lane == cas_lane) {
                            const u64 desired = pack_slot(key, (u32)__ldcs(&vals[idx]));
                            u64 expected      = eq0 ? pair.x : pair.y;
                            u64* sptr         = reinterpret_cast<u64*>(&t.buckets[base2 + cas_lane]) + (eq0 ? 0 : 1);
                            u64 old           = atomicCAS((unsigned long long*)sptr, expected, desired);
                            // Lost only to another upsert of this key: linearize just before it.
                            if (old == expected || key_of(old) == key) cas_res = 2;
                        }
                    }
                } else if (em_mask) {
                    cas_lane = __ffs(em_mask) - 1;
                    if (sub_lane == cas_lane) {
                        const u64 desired = pack_slot(key, (u32)__ldcs(&vals[idx]));
                        u64* sptr         = reinterpret_cast<u64*>(&t.buckets[base2 + cas_lane]) + (em0 ? 0 : 1);
                        u64 old           = atomicCAS((unsigned long long*)sptr, EMPTY_SLOT, desired);
                        if (old == EMPTY_SLOT) cas_res = 1;
                        else if (!Overwrite && key_of(old) == key) cas_res = 2;
                    }
                } else {
                    b = probe_next(b, step, nb);
                    if (b == start_b) {
                        if (sub_lane == 0) {
                            dev_aref<int>(*t.overflow).store(1, cuda::memory_order_relaxed);
                            if constexpr (WriteStatus) __stcs(&status[idx], (int)INSERT_FULL);
                        }
                        active = false; // table full
                    } else {
                        pair = t.buckets[(size_t)b * CG + sub_lane];
                    }
                }
            }

            const int res = __shfl_sync(FULL_MASK, cas_res, cas_lane, CG);
            if (active) {
                if (res) {
                    if constexpr (WriteStatus) {
                        if (sub_lane == 0) __stcs(&status[idx], (res == 1) ? (int)INSERT_NEW : (int)INSERT_EXISTS);
                    }
                    active = false;
                } else if (em_mask || (Overwrite && eq_mask)) {
                    // CAS failed: reload via device-coherent atomic_ref (guaranteed no stale L1)
                    pair = load_pair_coherent(&t.buckets[base2 + sub_lane]);
                }
            }
        } while (__any_sync(FULL_MASK, active));
    }
}

__global__ __launch_bounds__(BLOCK_SIZE)
void find_kernel(Table t, const int* __restrict__ keys,
                 int* __restrict__ out, int* __restrict__ found, int n) {
    const int lane32     = threadIdx.x & 31;
    const int sub_lane   = lane32 & (CG - 1);
    const int tile_shift = lane32 & ~(CG - 1);
    const int warp_base  = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 8;
    const int tile_in_w  = lane32 >> 2;
    const int warp_step  = ((gridDim.x * blockDim.x) >> 5) * 8;
    const u32 nb         = t.num_buckets;

    for (int base_idx = warp_base; base_idx < n; base_idx += warp_step) {
        const int idx = base_idx + tile_in_w;
        bool active   = (idx < n);
        u32 key = 0, b = 0, step = 1, start_b = 0;
        if (active) {
            key = (u32)__ldcs(&keys[idx]);
            probe_init(key, nb, b, step);
            start_b = b;
        }

        while (__any_sync(FULL_MASK, active)) {
            ulonglong2 pair{0, 0};
            u32 k0 = 0, k1 = 0;
            if (active) {
                pair = __ldg(&t.buckets[(size_t)b * CG + sub_lane]);
                k0   = key_of(pair.x);
                k1   = key_of(pair.y);
            }

            const bool eq0    = active && (k0 == key);
            const bool eq1    = active && (k1 == key);
            const u32 eq_mask = (__ballot_sync(FULL_MASK, eq0 | eq1) >> tile_shift) & 0xFu;
            const u32 em_mask =
                (__ballot_sync(FULL_MASK, active && ((k0 == EMPTY_KEY) | (k1 == EMPTY_KEY))) >> tile_shift) & 0xFu;

            const int w    = eq_mask ? (__ffs(eq_mask) - 1) : 0;
            const int my_v = eq0 ? val_of(pair.x) : val_of(pair.y);
            const int v    = __shfl_sync(FULL_MASK, my_v, w, CG);

            if (active) {
                if (eq_mask) {
                    if (sub_lane == 0) {
                        __stcs(&out[idx], v);
                        __stcs(&found[idx], 1);
                    }
                    active = false;
                } else if (em_mask) {
                    if (sub_lane == 0) __stcs(&found[idx], 0);
                    active = false;
                } else {
                    b = probe_next(b, step, nb);
                    if (b == start_b) {
                        if (sub_lane == 0) __stcs(&found[idx], 0);
                        active = false;
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(BLOCK_SIZE)
void erase_kernel(Table t, const int* __restrict__ keys, int* __restrict__ erased, int n) {
    const int lane32     = threadIdx.x & 31;
    const int sub_lane   = lane32 & (CG - 1);
    const int tile_shift = lane32 & ~(CG - 1);
    const int warp_base  = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 8;
    const int tile_in_w  = lane32 >> 2;
    const int warp_step  = ((gridDim.x * blockDim.x) >> 5) * 8;
    const u32 nb         = t.num_buckets;

    for (int base_idx = warp_base; base_idx < n; base_idx += warp_step) {
        const int idx = base_idx + tile_in_w;
        bool active   = (idx < n);
        u32 key = 0, b = 0, step = 1, start_b = 0;
        ulonglong2 pair{0, 0};
        if (active) {
            key = (u32)__ldcs(&keys[idx]);
            probe_init(key, nb, b, step);
            start_b = b;
            pair    = t.buckets[(size_t)b * CG + sub_lane];
        }

        do {
            const size_t base2 = (size_t)b * CG;
            const u32 k0       = active ? key_of(pair.x) : 0u;
            const u32 k1       = active ? key_of(pair.y) : 0u;

            const bool eq0    = active && (k0 == key);
            const bool eq1    = active && (k1 == key);
            const u32 eq_mask = (__ballot_sync(FULL_MASK, eq0 | eq1) >> tile_shift) & 0xFu;
            const u32 em_mask =
                (__ballot_sync(FULL_MASK, active && ((k0 == EMPTY_KEY) | (k1 == EMPTY_KEY))) >> tile_shift) & 0xFu;

            int cas_status = 0; // 1 = erased, 2 = already gone, 0 = retry
            const int w    = eq_mask ? (__ffs(eq_mask) - 1) : 0;
            if (active && eq_mask && sub_lane == w) {
                u64 expected = eq0 ? pair.x : pair.y;
                u64* sptr    = reinterpret_cast<u64*>(&t.buckets[base2 + w]) + (eq0 ? 0 : 1);
                u64 old      = atomicCAS((unsigned long long*)sptr, expected, ERASED_SLOT);
                if (old == expected) cas_status = 1;
                else if (key_of(old) != key) cas_status = 2;
            }
            const int status = __shfl_sync(FULL_MASK, cas_status, w, CG);

            if (active) {
                if (eq_mask) {
                    if (status == 1) {
                        if (sub_lane == 0 && erased) __stcs(&erased[idx], 1);
                        active = false;
                    } else if (status == 2) {
                        if (sub_lane == 0 && erased) __stcs(&erased[idx], 0);
                        active = false;
                    } else {
                        // CAS failed (concurrent update): reload via device-coherent atomic_ref
                        pair = load_pair_coherent(&t.buckets[base2 + sub_lane]);
                    }
                } else if (em_mask) {
                    if (sub_lane == 0 && erased) __stcs(&erased[idx], 0);
                    active = false;
                } else {
                    b = probe_next(b, step, nb);
                    if (b == start_b) {
                        if (sub_lane == 0 && erased) __stcs(&erased[idx], 0);
                        active = false;
                    } else {
                        pair = t.buckets[(size_t)b * CG + sub_lane];
                    }
                }
            }
        } while (__any_sync(FULL_MASK, active));
    }
}

// Rehash all live entries from `src` into fresh tombstone-free table `dst`.
__global__ __launch_bounds__(BLOCK_SIZE)
void rehash_kernel(Table src, Table dst) {
    const int lane32     = threadIdx.x & 31;
    const int sub_lane   = lane32 & (CG - 1);
    const int tile_shift = lane32 & ~(CG - 1);
    const size_t total   = (size_t)src.num_buckets * BUCKET_SLOTS;
    const u64* src_slots = reinterpret_cast<const u64*>(src.buckets);
    const size_t warp_b  = ((size_t)(blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 8;
    const size_t tile_w  = (size_t)(lane32 >> 2);
    const size_t warp_s  = ((size_t)(gridDim.x * blockDim.x) >> 5) * 8;
    const u32 dst_nb     = dst.num_buckets;

    for (size_t base_idx = warp_b; base_idx < total; base_idx += warp_s) {
        const size_t idx = base_idx + tile_w;
        u64 desired      = EMPTY_SLOT;
        u32 key          = EMPTY_KEY;
        bool active      = false;
        u32 b = 0, step = 1, start_b = 0;
        ulonglong2 pair{0, 0};

        if (idx < total) {
            desired = __ldcs(&src_slots[idx]);
            key     = key_of(desired);
            if (key != EMPTY_KEY && key != ERASED_KEY) {
                active = true;
                probe_init(key, dst_nb, b, step);
                start_b = b;
                pair    = dst.buckets[(size_t)b * CG + sub_lane];
            }
        }

        while (__any_sync(FULL_MASK, active)) {
            const size_t base2 = (size_t)b * CG;
            const u32 k0       = active ? key_of(pair.x) : 0u;
            const u32 k1       = active ? key_of(pair.y) : 0u;

            const bool em0    = active && (k0 == EMPTY_KEY);
            const bool em1    = active && (k1 == EMPTY_KEY);
            const u32 em_mask = (__ballot_sync(FULL_MASK, em0 | em1) >> tile_shift) & 0xFu;

            int cas_done = 0;
            int cas_lane = 0;
            if (active) {
                if (em_mask) {
                    cas_lane = __ffs(em_mask) - 1;
                    if (sub_lane == cas_lane) {
                        u64* sptr = reinterpret_cast<u64*>(&dst.buckets[base2 + cas_lane]) + (em0 ? 0 : 1);
                        u64 old   = atomicCAS((unsigned long long*)sptr, EMPTY_SLOT, desired);
                        if (old == EMPTY_SLOT) cas_done = 1;
                    }
                } else {
                    b = probe_next(b, step, dst_nb);
                    if (b == start_b) {
                        if (sub_lane == 0) dev_aref<int>(*dst.overflow).store(1, cuda::memory_order_relaxed);
                        active = false;
                    } else {
                        pair = dst.buckets[(size_t)b * CG + sub_lane];
                    }
                }
            }

            const int done = __shfl_sync(FULL_MASK, cas_done, cas_lane, CG);
            if (active) {
                if (done) {
                    active = false;
                } else if (em_mask) {
                    // CAS failed: reload via device-coherent atomic_ref (guaranteed no stale L1)
                    pair = load_pair_coherent(&dst.buckets[base2 + sub_lane]);
                }
            }
        }
    }
}

// ------------------------------------------------------------------ host helpers

namespace detail {

inline bool is_prime(u32 n) {
    if (n < 2u) return false;
    if ((n & 1u) == 0u) return n == 2u;
    if (n % 3u == 0u) return n == 3u;
    for (u32 i = 5u; (u64)i * i <= n; i += 6u) {
        if (n % i == 0u || n % (i + 2u) == 0u) return false;
    }
    return true;
}

inline u32 next_prime(u32 n) {
    if (n <= 2u) return 2u;
    if ((n & 1u) == 0u) ++n;
    while (!is_prime(n)) n += 2u;
    return n;
}

inline int grid_for(size_t n) {
    constexpr size_t tiles_per_block = BLOCK_SIZE / CG;
    size_t blocks = (n + tiles_per_block - 1) / tiles_per_block;
    return (int)std::max<size_t>(1, std::min<size_t>(blocks, 1ULL << 20));
}

}  // namespace detail

// Allocate a table with at least `min_slots` slots (rounded up to a prime number of
// 8-slot buckets).
inline Table make_table(size_t min_slots) {
    u32 nb = detail::next_prime(
        (u32)std::max<size_t>(2, (min_slots + BUCKET_SLOTS - 1) / BUCKET_SLOTS));
    Table t{};
    t.num_buckets = nb;
    size_t bytes  = (size_t)nb * BUCKET_SLOTS * sizeof(u64);
    cudaMalloc(&t.buckets, bytes);
    cudaMalloc(&t.overflow, sizeof(int));
    cudaMemset(t.buckets, 0xFF, bytes);     // all EMPTY_SLOT
    cudaMemset(t.overflow, 0, sizeof(int)); // no overflow
    return t;
}

// Allocate a table sized for `n_keys` keys at target load factor (default 0.70).
inline Table make_table_for_keys(size_t n_keys, double load_factor = DEFAULT_LOAD_FACTOR) {
    size_t slots = (size_t)std::ceil((double)std::max<size_t>(1, n_keys) / load_factor);
    return make_table(slots);
}

inline void free_table(Table& t) {
    cudaFree(t.buckets);
    cudaFree(t.overflow);
    t = Table{};
}

// true if some insert was dropped because the table was full (synchronizes)
inline bool table_overflowed(const Table& t) {
    int h = 0;
    cudaMemcpy(&h, t.overflow, sizeof(int), cudaMemcpyDeviceToHost);
    return h != 0;
}

inline void clear_overflow(const Table& t, cudaStream_t stream = 0) {
    cudaMemsetAsync(t.overflow, 0, sizeof(int), stream);
}

inline size_t table_capacity(const Table& t) {
    return (size_t)t.num_buckets * BUCKET_SLOTS;
}

// Compact live entries into a tombstone-free table (or resize if new_min_slots > 0).
// Call between kernels.
inline void table_rehash(Table& t, size_t new_min_slots = 0, cudaStream_t stream = 0) {
    size_t target = new_min_slots ? new_min_slots : table_capacity(t);
    Table dst = make_table(target);
    rehash_kernel<<<detail::grid_for(table_capacity(t)), BLOCK_SIZE, 0, stream>>>(t, dst);
    cudaStreamSynchronize(stream);
    cudaFree(t.buckets);
    cudaFree(t.overflow);
    t = dst;
}

// status[i] = InsertResult of d_keys[i] (pass nullptr if not needed)
inline void table_insert(Table& t, const int* d_keys, const int* d_vals, int n,
                         int* d_status = nullptr, cudaStream_t stream = 0) {
    if (n <= 0) return;
    if (d_status)
        insert_kernel<false, true><<<detail::grid_for((size_t)n), BLOCK_SIZE, 0, stream>>>(
            t, d_keys, d_vals, n, d_status);
    else
        insert_kernel<false, false><<<detail::grid_for((size_t)n), BLOCK_SIZE, 0, stream>>>(
            t, d_keys, d_vals, n);
}

// status[i] = InsertResult of d_keys[i] (pass nullptr if not needed)
inline void table_insert_or_assign(Table& t, const int* d_keys, const int* d_vals, int n,
                                   int* d_status = nullptr, cudaStream_t stream = 0) {
    if (n <= 0) return;
    if (d_status)
        insert_kernel<true, true><<<detail::grid_for((size_t)n), BLOCK_SIZE, 0, stream>>>(
            t, d_keys, d_vals, n, d_status);
    else
        insert_kernel<true, false><<<detail::grid_for((size_t)n), BLOCK_SIZE, 0, stream>>>(
            t, d_keys, d_vals, n);
}

inline void table_find(const Table& t, const int* d_keys, int* d_out, int* d_found, int n,
                       cudaStream_t stream = 0) {
    if (n <= 0) return;
    find_kernel<<<detail::grid_for((size_t)n), BLOCK_SIZE, 0, stream>>>(t, d_keys, d_out, d_found, n);
}

inline void table_erase(Table& t, const int* d_keys, int* d_erased, int n,
                        cudaStream_t stream = 0) {
    if (n <= 0) return;
    erase_kernel<<<detail::grid_for((size_t)n), BLOCK_SIZE, 0, stream>>>(t, d_keys, d_erased, n);
}

}  // namespace warp_coop
