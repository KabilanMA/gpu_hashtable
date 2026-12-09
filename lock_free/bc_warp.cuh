// Bucketed cuckoo hash table (BCHT), cooperative-group version.
// Same host/device API as open_addressing_warp.cuh:
//   make_table, free_table, table_insert, find_kernel, erase_kernel, resize,
//   and tile operations insert / find / erase with cooperative_* work queues.
//
// Layout: num_buckets buckets of kBucket slots; slot = packed (key << 32 | value), so one
// 64-bit CAS or exchange changes key and value together. A key lives in one of its three
// candidate buckets hf0/hf1/hf2. A tile of kBucket threads handles one operation at a
// time, one lane per slot of a bucket: ballot finds the key / an empty slot, one elected
// lane does the atomic, shfl hands its result to the tile.
//
//   find:   look in the three candidate buckets.
//   erase:  CAS (key, v) -> empty. No tombstones: find always checks all three buckets.
//   insert: 1. key in a candidate bucket: CAS the new value in (as in the open-addressing
//              tables, a failed CAS that still sees the key counts as done).
//           2. else CAS it into the first empty slot of b0, b1, b2, re-checking each
//              bucket for the key on the way.
//           3. all three full: CAS it into b0 at a slot fixed by the key (so concurrent
//              inserts of the same key fight over the same slot and only one wins), then
//              carry the evicted pair to its next bucket, exchanging with random victims
//              (cuckoo chain), at most kMaxCuckooChain steps.
//
// Concurrency: operations of one kernel are lock-free and safe together; this includes
// many inserts of the same key (insert_hot). Limits, as in other lock-free cuckoo tables:
//   - a pair carried along a cuckoo chain is in no bucket for a moment, so a find or erase
//     running at the same time can miss it, and an insert of that same key at that moment
//     can store it twice. Batches of one kind of operation (as the benchmark runs) are
//     fine unless a key repeats in an insert batch while the table is nearly full.
//   - a chain longer than kMaxCuckooChain drops the carried pair and counts it in
//     t.failed (see table_failed()). MAX_LOAD keeps the table far below that point.
//
// Reserved key: -1 (empty). Values are not interpreted.
// Kernels need 1D blocks whose size is a multiple of kBucket.
#pragma once
#include <cassert>
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda.h>
#include <cuda_runtime.h>

namespace cg = cooperative_groups;

#ifndef BC_BUCKET
#define BC_BUCKET 4
#endif
#ifndef BC_MAX_LOAD
#define BC_MAX_LOAD 0.8
#endif
constexpr int kBucket = BC_BUCKET;       // slots per bucket = threads per tile
static_assert(kBucket > 0 && kBucket <= 32 && (kBucket & (kBucket - 1)) == 0, "bucket: power of 2, <= 32");
constexpr int kMaxCuckooChain = 256;
constexpr double MAX_LOAD = BC_MAX_LOAD; // grow when live keys / capacity would exceed this

using tile_type = cg::thread_block_tile<kBucket>;
using packed_type = unsigned long long;

constexpr int kEmptyKey = -1;
constexpr packed_type kEmptyPair = 0xffffffffffffffffull;   // (kEmptyKey, -1): all 0xFF bytes

__host__ __device__ inline packed_type pack(int key, int val) {
    return ((packed_type)(unsigned)key << 32) | (unsigned)val;
}
__host__ __device__ inline int unpack_key(packed_type p) { return (int)(unsigned)(p >> 32); }
__host__ __device__ inline int unpack_val(packed_type p) { return (int)(unsigned)p; }

struct GpuBCHashTable {
    int num_buckets;        // power of 2, grows
    int mask;               // num_buckets - 1
    int capacity;           // num_buckets * kBucket slots
    packed_type* slots;     // [capacity] bucket b = slots[b*kBucket .. b*kBucket + kBucket-1]
    int* size;              // [1] live keys
    int* failed;            // [1] pairs dropped by over-long cuckoo chains (should stay 0)
};

// capacity: number of slots, power of 2 (rounded up to one bucket).
GpuBCHashTable make_table(int capacity) {
    assert(capacity > 0 && (capacity & (capacity - 1)) == 0);
    if (capacity < kBucket) capacity = kBucket;

    GpuBCHashTable t{};
    t.num_buckets = capacity / kBucket;
    t.mask = t.num_buckets - 1;
    t.capacity = capacity;

    cudaMalloc(&t.slots, capacity * sizeof(packed_type));
    cudaMalloc(&t.size, sizeof(int));
    cudaMalloc(&t.failed, sizeof(int));

    cudaMemset(t.slots, 0xFF, capacity * sizeof(packed_type));   // all kEmptyPair
    cudaMemset(t.size, 0, sizeof(int));
    cudaMemset(t.failed, 0, sizeof(int));
    return t;
}

void free_table(GpuBCHashTable& t) {
    cudaFree(t.slots);
    cudaFree(t.size); cudaFree(t.failed);
}

// Pairs lost to cuckoo chain failures so far (waits for earlier kernels).
int table_failed(const GpuBCHashTable& t) {
    int f;
    cudaMemcpy(&f, t.failed, sizeof(int), cudaMemcpyDeviceToHost);
    return f;
}

// One relaxed 64-bit load: key and value are read from the same instant.
__device__ inline packed_type load_slot(packed_type* p) {
    return cuda::atomic_ref<packed_type, cuda::thread_scope_device>(*p).load(cuda::memory_order_relaxed);
}

__host__ __device__ inline unsigned mix_hash(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
__host__ __device__ inline unsigned hf0(int k) { return mix_hash((unsigned)k ^ 0x243f6a88u); }
__host__ __device__ inline unsigned hf1(int k) { return mix_hash((unsigned)k ^ 0x85a308d3u); }
__host__ __device__ inline unsigned hf2(int k) { return mix_hash((unsigned)k ^ 0x13198a2eu); }

// The bucket a pair moves to when evicted from bucket `from`: the candidate after it.
__device__ inline int next_bucket(int key, int from, int mask) {
    int b0 = hf0(key) & mask, b1 = hf1(key) & mask, b2 = hf2(key) & mask;
    if (from == b0) return b1;
    if (from == b1) return b2;
    return b0;
}

__device__ void warp_count(int* counter, bool flag, int sign) {
    unsigned active = __activemask();
    unsigned votes = __ballot_sync(active, flag);
    if (votes && (threadIdx.x & 31) == __ffs(active) - 1)   // lowest active lane
        atomicAdd(counter, sign * __popc(votes));
}

// ---------------------------------------------------------------- tile operations
// All lanes of the tile pass the SAME key (and value); all lanes get the same result.

// Carry `pair`, just evicted from bucket `from`, along a cuckoo chain until it lands in
// an empty slot. Returns false if the chain gets too long (pair dropped).
__device__ bool relocate(tile_type tile, GpuBCHashTable t, packed_type pair, int from) {
    int lane = tile.thread_rank();
    int key = unpack_key(pair);
    int bucket = next_bucket(key, from, t.mask);
    unsigned rng = hf1(key) ^ (unsigned)from;
    int steps = 0;
    bool done = false;
    bool ok = false;

    while (!done) {
        packed_type cur = load_slot(&t.slots[bucket * kBucket + lane]);
        unsigned empty = tile.ballot(unpack_key(cur) == kEmptyKey);
        if (empty) {
            int src = __ffs(empty) - 1;
            packed_type prev = 0;
            if (lane == src)
                prev = atomicCAS(&t.slots[bucket * kBucket + src], kEmptyPair, pair);
            prev = tile.shfl(prev, src);
            if (prev == kEmptyPair) {
                ok = true;
                done = true;
            }
            // else: slot taken meanwhile: reload this bucket
        } else if (steps == kMaxCuckooChain) {
            done = true;                // give up: pair dropped
        } else {
            // Bucket full: swap our pair with a random victim and carry the victim on.
            // Every lane keeps the same rng state.
            rng = mix_hash(rng + 0x9e3779b9u);
            int victim = rng & (kBucket - 1);
            packed_type old = 0;
            if (lane == victim)
                old = atomicExch(&t.slots[bucket * kBucket + victim], pair);
            old = tile.shfl(old, victim);
            if (unpack_key(old) == kEmptyKey) {
                ok = true;              // the victim slot had just been emptied
                done = true;
            } else {
                pair = old;
                key = unpack_key(pair);
                from = bucket;
                bucket = next_bucket(key, from, t.mask);
                steps++;
            }
        }
    }
    return ok;
}

// Return true if the key was new, false if it existed (value overwritten) or the
// insert failed (counted in t.failed).
__device__ bool insert(tile_type tile, GpuBCHashTable t, int key, int val) {
    int lane = tile.thread_rank();
    packed_type desired = pack(key, val);
    int cand[3] = {(int)(hf0(key) & t.mask), (int)(hf1(key) & t.mask), (int)(hf2(key) & t.mask)};
    bool done = false;
    bool inserted = false;

    while (!done) {
        bool restart = false;

        // 1. Key already in a candidate bucket: update its value.
        int i = 0;
        while (!done && !restart && i < 3) {
            packed_type cur = load_slot(&t.slots[cand[i] * kBucket + lane]);
            unsigned match = tile.ballot(unpack_key(cur) == key);
            if (match) {
                int src = __ffs(match) - 1;
                packed_type prev = 0;
                if (lane == src)
                    prev = atomicCAS(&t.slots[cand[i] * kBucket + src], cur, desired);
                prev = tile.shfl(prev, src);
                packed_type expected = tile.shfl(cur, src);
                // Success, or another insert of this key changed the value first: done.
                // Otherwise the pair was moved or erased: start over.
                if (prev == expected || unpack_key(prev) == key)
                    done = true;
                else
                    restart = true;
            }
            i++;
        }

        // 2. Key absent: CAS it into the first empty slot of b0, b1, b2. Each bucket
        //    is checked for the key again, in case another insert just put it there.
        i = 0;
        while (!done && !restart && i < 3) {
            packed_type cur = load_slot(&t.slots[cand[i] * kBucket + lane]);
            unsigned match = tile.ballot(unpack_key(cur) == key);
            unsigned empty = tile.ballot(unpack_key(cur) == kEmptyKey);
            if (match) {
                restart = true;         // inserted meanwhile: go update it
            } else if (empty) {
                int src = __ffs(empty) - 1;
                packed_type prev = 0;
                if (lane == src)
                    prev = atomicCAS(&t.slots[cand[i] * kBucket + src], kEmptyPair, desired);
                prev = tile.shfl(prev, src);
                if (prev == kEmptyPair) {
                    inserted = true;
                    done = true;
                }
                // else: slot taken meanwhile: reload this bucket (i unchanged)
            } else {
                i++;
            }
        }

        // 3. All three buckets full: take a slot of b0 chosen by the key, by CAS, and
        //    carry its pair away. Concurrent inserts of this key pick the same slot, so
        //    only one of them can win; the others start over and find the key.
        if (!done && !restart) {
            packed_type cur = load_slot(&t.slots[cand[0] * kBucket + lane]);
            unsigned match = tile.ballot(unpack_key(cur) == key);
            int victim = (int)(hf2(key) >> 8) & (kBucket - 1);
            packed_type expected = tile.shfl(cur, victim);
            if (!match && unpack_key(expected) != kEmptyKey) {
                packed_type prev = 0;
                if (lane == victim)
                    prev = atomicCAS(&t.slots[cand[0] * kBucket + victim], expected, desired);
                prev = tile.shfl(prev, victim);
                if (prev == expected) {
                    inserted = true;
                    done = true;
                    if (!relocate(tile, t, expected, cand[0]) && lane == 0)
                        atomicAdd(t.failed, 1);
                }
            }
            // otherwise the bucket changed under us: start over
        }
    }
    return inserted;
}

__device__ bool find(tile_type tile, GpuBCHashTable t, int key, int* out) {
    int lane = tile.thread_rank();
    int cand[3] = {(int)(hf0(key) & t.mask), (int)(hf1(key) & t.mask), (int)(hf2(key) & t.mask)};
    bool found = false;
    int i = 0;

    while (!found && i < 3) {
        packed_type cur = load_slot(&t.slots[cand[i] * kBucket + lane]);
        unsigned match = tile.ballot(unpack_key(cur) == key);
        if (match) {
            int src = __ffs(match) - 1;
            *out = tile.shfl(unpack_val(cur), src);
            found = true;
        }
        i++;
    }
    return found;
}

__device__ bool erase(tile_type tile, GpuBCHashTable t, int key) {
    int lane = tile.thread_rank();
    int cand[3] = {(int)(hf0(key) & t.mask), (int)(hf1(key) & t.mask), (int)(hf2(key) & t.mask)};
    bool done = false;
    bool erased = false;
    int i = 0;

    while (!done) {
        packed_type cur = load_slot(&t.slots[cand[i] * kBucket + lane]);
        unsigned match = tile.ballot(unpack_key(cur) == key);
        if (match) {
            // CAS (key, v) -> empty by the lane that holds the key.
            int src = __ffs(match) - 1;
            packed_type prev = 0;
            if (lane == src)
                prev = atomicCAS(&t.slots[cand[i] * kBucket + src], cur, kEmptyPair);
            prev = tile.shfl(prev, src);
            packed_type expected = tile.shfl(cur, src);
            if (prev == expected) {
                erased = true;
                done = true;
            } else if (unpack_key(prev) != key) {
                i = 0;                  // moved or erased meanwhile: look again from b0
            }
            // else: value changed: retry this bucket
        } else {
            i++;
            if (i == 3)
                done = true;            // absent
        }
    }
    return erased;
}

// ---------------------------------------------------------------- work queues
// Each thread brings its OWN operation (or none). Every thread of the tile must call.

__device__ bool cooperative_insert(tile_type tile, GpuBCHashTable t, bool to_insert, int key, int val) {
    bool result = false;
    while (unsigned work_queue = tile.ballot(to_insert)) {
        int owner = __ffs(work_queue) - 1;
        int k = tile.shfl(key, owner);
        int v = tile.shfl(val, owner);
        bool r = insert(tile, t, k, v);     // the tile works on the owner's pair
        if (tile.thread_rank() == owner) {
            to_insert = false;
            result = r;
        }
    }
    return result;
}

__device__ bool cooperative_find(tile_type tile, GpuBCHashTable t, bool to_find, int key, int* out) {
    bool result = false;
    while (unsigned work_queue = tile.ballot(to_find)) {
        int owner = __ffs(work_queue) - 1;
        int k = tile.shfl(key, owner);
        int v = 0;
        bool r = find(tile, t, k, &v);
        if (tile.thread_rank() == owner) {
            to_find = false;
            result = r;
            if (r) *out = v;
        }
    }
    return result;
}

__device__ bool cooperative_erase(tile_type tile, GpuBCHashTable t, bool to_erase, int key) {
    bool result = false;
    while (unsigned work_queue = tile.ballot(to_erase)) {
        int owner = __ffs(work_queue) - 1;
        int k = tile.shfl(key, owner);
        bool r = erase(tile, t, k);
        if (tile.thread_rank() == owner) {
            to_erase = false;
            result = r;
        }
    }
    return result;
}

// ---------------------------------------------------------------- kernels
// Grid-stride loops step a whole block at a time, so every thread of a tile runs the
// same number of iterations (threads past the end join in with no operation).

// One thread per old slot: live pairs are inserted into the new table `nt` by tiles.
__global__ void rehash_kernel(GpuBCHashTable t, GpuBCHashTable nt) {
    tile_type tile = cg::tiled_partition<kBucket>(cg::this_thread_block());
    for (int base = blockIdx.x * blockDim.x; base < t.capacity; base += gridDim.x * blockDim.x) {
        int s = base + threadIdx.x;
        packed_type e = s < t.capacity ? t.slots[s] : kEmptyPair;
        bool live = unpack_key(e) != kEmptyKey;
        cooperative_insert(tile, nt, live, unpack_key(e), unpack_val(e));
    }
}

void resize(GpuBCHashTable& t, int new_capacity) {
    GpuBCHashTable nt = t;      // shares size and failed
    nt.capacity = new_capacity;
    nt.num_buckets = new_capacity / kBucket;
    nt.mask = nt.num_buckets - 1;
    cudaMalloc(&nt.slots, new_capacity * sizeof(packed_type));
    cudaMemset(nt.slots, 0xFF, new_capacity * sizeof(packed_type));   // all kEmptyPair
    rehash_kernel<<<(t.capacity + 255) / 256, 256>>>(t, nt);          // size not counted
    cudaFree(t.slots);
    t = nt;
}

__global__ void insert_kernel(GpuBCHashTable t, const int* k, const int* v, int n) {
    tile_type tile = cg::tiled_partition<kBucket>(cg::this_thread_block());
    for (int base = blockIdx.x * blockDim.x; base < n; base += gridDim.x * blockDim.x) {
        int i = base + threadIdx.x;
        bool has = i < n;
        bool added = cooperative_insert(tile, t, has, has ? k[i] : 0, has ? v[i] : 0);
        warp_count(t.size, added, +1);
    }
}

void table_insert(GpuBCHashTable& t, const int* k, const int* v, int n) {
    int size;
    cudaMemcpy(&size, t.size, sizeof(int), cudaMemcpyDeviceToHost);   // waits for earlier kernels

    // Largest possible size after this batch: assume every key is new.
    // Grow in advance so cuckoo chains stay short.
    if ((double)(size + (long long)n) > MAX_LOAD * t.capacity) {
        long long cap = t.capacity;
        while ((double)(size + (long long)n) > MAX_LOAD * cap)
            cap *= 2;
        resize(t, (int)cap);
    }

    insert_kernel<<<(n + 255) / 256, 256>>>(t, k, v, n);
}

// out[i]   = value of k[i] (left unchanged if absent)
// found[i] = 1 if k[i] is in the table, else 0
__global__ void find_kernel(GpuBCHashTable t, const int* k, int* out, int* found, int n) {
    tile_type tile = cg::tiled_partition<kBucket>(cg::this_thread_block());
    for (int base = blockIdx.x * blockDim.x; base < n; base += gridDim.x * blockDim.x) {
        int i = base + threadIdx.x;
        bool has = i < n;
        int v;
        bool f = cooperative_find(tile, t, has, has ? k[i] : 0, &v);
        if (has) {
            found[i] = f;
            if (f) out[i] = v;
        }
    }
}

// erased[i] = 1 if k[i] was present and removed (pass nullptr if you don't need it)
__global__ void erase_kernel(GpuBCHashTable t, const int* k, int* erased, int n) {
    tile_type tile = cg::tiled_partition<kBucket>(cg::this_thread_block());
    for (int base = blockIdx.x * blockDim.x; base < n; base += gridDim.x * blockDim.x) {
        int i = base + threadIdx.x;
        bool has = i < n;
        bool e = cooperative_erase(tile, t, has, has ? k[i] : 0);
        warp_count(t.size, e, -1);
        if (has && erased)
            erased[i] = e;
    }
}

// find_kernel <<<(n + 255) / 256, 256>>>(table, d_keys, d_out, d_found, n);
// erase_kernel<<<(n + 255) / 256, 256>>>(table, d_keys, d_erased, n);
