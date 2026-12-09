#pragma once
#include <cassert>
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda.h>
#include <cuda_runtime.h>

namespace cg = cooperative_groups;

#ifndef OA_TILE
#define OA_TILE 4
#endif
constexpr int kTile = OA_TILE;          // threads per tile = slots per window
static_assert(kTile > 0 && kTile <= 32 && (kTile & (kTile - 1)) == 0, "tile: power of 2, <= 32");

using tile_type = cg::thread_block_tile<kTile>;
using packed_type = unsigned long long;

constexpr int kEmptyKey = -1;
constexpr int kTombstone = -2;
constexpr packed_type kEmptyPair = 0xffffffffffffffffull;   // (kEmptyKey, -1): all 0xFF bytes
constexpr packed_type kTombstonePair = ((packed_type)(unsigned)kTombstone << 32);   // (kTombstone, 0)
constexpr double MAX_LOAD = 0.5;        // grow when used slots / capacity would exceed this

__host__ __device__ inline packed_type pack(int key, int val) {
    return ((packed_type)(unsigned)key << 32) | (unsigned)val;
}
__host__ __device__ inline int unpack_key(packed_type p) { return (int)(unsigned)(p >> 32); }
__host__ __device__ inline int unpack_val(packed_type p) { return (int)(unsigned)p; }

struct GpuLFWHashTable {
    int capacity;           // number of slots, power of 2, >= kTile, grows
    int mask;               // capacity - 1
    packed_type* slots;     // [capacity] packed (key, value); kEmptyPair = unused
    int* size;              // [1] live keys
    int* used;              // [1] slots ever claimed (live + tombstones); drives resize
};

GpuLFWHashTable make_table(int capacity) {
    assert(capacity > 0 && (capacity & (capacity - 1)) == 0);
    if (capacity < kTile) capacity = kTile;     // at least one whole window

    GpuLFWHashTable t{};
    t.capacity = capacity;
    t.mask = capacity - 1;

    cudaMalloc(&t.slots, capacity * sizeof(packed_type));
    cudaMalloc(&t.size, sizeof(int));
    cudaMalloc(&t.used, sizeof(int));

    cudaMemset(t.slots, 0xFF, capacity * sizeof(packed_type));   // all kEmptyPair
    cudaMemset(t.size, 0, sizeof(int));
    cudaMemset(t.used, 0, sizeof(int));
    return t;
}

void free_table(GpuLFWHashTable& t) {
    cudaFree(t.slots);
    cudaFree(t.size); cudaFree(t.used);
}

// One relaxed 64-bit load: key and value are read from the same instant.
__device__ inline packed_type load_slot(packed_type* p) {
    return cuda::atomic_ref<packed_type, cuda::thread_scope_device>(*p).load(cuda::memory_order_relaxed);
}

__host__ __device__ inline int hash_int(int k) {
    unsigned x = k;
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    return (int)x;
}

// First slot of the key's first window (aligned to kTile).
__host__ __device__ inline int first_window(int key, int mask) {
    return (hash_int(key) & mask) & ~(kTile - 1);
}

__device__ void warp_count(int* counter, bool flag, int sign) {
    unsigned active = __activemask();
    unsigned votes = __ballot_sync(active, flag);
    if (votes && (threadIdx.x & 31) == __ffs(active) - 1)   // lowest active lane
        atomicAdd(counter, sign * __popc(votes));
}

// ---------------------------------------------------------------- tile operations
// All lanes of the tile pass the SAME key (and value); all lanes get the same result.

// Return true if the key was new, false if it existed (value overwritten) or the
// table is full (insert dropped). *claimed: this call took an empty slot.
// Tombstones are skipped, never reused (the key may be live further along).
__device__ bool insert(tile_type tile, GpuLFWHashTable t, int key, int val, bool* claimed) {
    int base = first_window(key, t.mask);
    int lane = tile.thread_rank();
    int probes = 0;
    bool done = false;
    bool inserted = false;
    packed_type desired = pack(key, val);
    *claimed = false;

    while (!done) {
        packed_type cur = load_slot(&t.slots[base + lane]);
        int k = unpack_key(cur);
        unsigned match = tile.ballot(k == key);
        unsigned empty = tile.ballot(k == kEmptyKey);

        if (match) {
            // Our key: CAS (key, old) -> (key, val) by the lane that holds it.
            int src = __ffs(match) - 1;
            packed_type prev = 0;
            if (lane == src)
                prev = atomicCAS(&t.slots[base + src], cur, desired);
            prev = tile.shfl(prev, src);
            packed_type expected = tile.shfl(cur, src);
            // Success, or another insert of this key changed the value first (a
            // tombstone never becomes a key again, so it is the same live entry):
            // our write counts as made just before theirs. Otherwise the key was
            // erased: reload this window and go on.
            if (prev == expected || unpack_key(prev) == key)
                done = true;
        } else if (empty) {
            // Key absent up to here: claim the first empty slot, key and value together.
            int src = __ffs(empty) - 1;
            packed_type prev = 0;
            if (lane == src)
                prev = atomicCAS(&t.slots[base + src], kEmptyPair, desired);
            prev = tile.shfl(prev, src);
            if (prev == kEmptyPair) {
                *claimed = true;
                inserted = true;
                done = true;
            }
            // else: lost the slot to another insert (maybe of this key): reload window
        } else {
            // no key, no empty slot: next window
            base = (base + kTile) & t.mask;
            probes += kTile;
            if (probes >= t.capacity)   // table full: insert dropped
                done = true;
        }
    }
    return inserted;
}

__device__ bool find(tile_type tile, GpuLFWHashTable t, int key, int* out) {
    int base = first_window(key, t.mask);
    int lane = tile.thread_rank();
    int probes = 0;
    bool done = false;
    bool found = false;

    while (!done) {
        packed_type cur = load_slot(&t.slots[base + lane]);
        int k = unpack_key(cur);
        unsigned match = tile.ballot(k == key);
        unsigned empty = tile.ballot(k == kEmptyKey);

        if (match) {
            int src = __ffs(match) - 1;
            *out = tile.shfl(unpack_val(cur), src);
            found = true;
            done = true;
        } else if (empty) {
            done = true;                // end of the probe sequence: absent
        } else {
            base = (base + kTile) & t.mask;
            probes += kTile;
            if (probes >= t.capacity)
                done = true;
        }
    }
    return found;
}

__device__ bool erase(tile_type tile, GpuLFWHashTable t, int key) {
    int base = first_window(key, t.mask);
    int lane = tile.thread_rank();
    int probes = 0;
    bool done = false;
    bool erased = false;

    while (!done) {
        packed_type cur = load_slot(&t.slots[base + lane]);
        int k = unpack_key(cur);
        unsigned match = tile.ballot(k == key);
        unsigned empty = tile.ballot(k == kEmptyKey);

        if (match) {
            // CAS (key, v) -> (kTombstone, 0) by the lane that holds the key.
            int src = __ffs(match) - 1;
            packed_type prev = 0;
            if (lane == src)
                prev = atomicCAS(&t.slots[base + src], cur, kTombstonePair);
            prev = tile.shfl(prev, src);
            packed_type expected = tile.shfl(cur, src);
            if (prev == expected) {
                erased = true;
                done = true;
            }
            // else: the value changed (retry) or another erase won (the key may have
            // been inserted again further on): either way reload this window.
        } else if (empty) {
            done = true;                // absent
        } else {
            base = (base + kTile) & t.mask;
            probes += kTile;
            if (probes >= t.capacity)
                done = true;
        }
    }
    return erased;
}

// ---------------------------------------------------------------- work queues
// Each thread brings its OWN operation (or none). Every thread of the tile must call.

__device__ bool cooperative_insert(tile_type tile, GpuLFWHashTable t, bool to_insert, int key, int val, bool* claimed) {
    bool result = false;
    *claimed = false;
    while (unsigned work_queue = tile.ballot(to_insert)) {
        int owner = __ffs(work_queue) - 1;
        int k = tile.shfl(key, owner);
        int v = tile.shfl(val, owner);
        bool c;
        bool r = insert(tile, t, k, v, &c);   // the tile works on the owner's pair
        if (tile.thread_rank() == owner) {
            to_insert = false;
            result = r;
            *claimed = c;
        }
    }
    return result;
}

__device__ bool cooperative_find(tile_type tile, GpuLFWHashTable t, bool to_find, int key, int* out) {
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

__device__ bool cooperative_erase(tile_type tile, GpuLFWHashTable t, bool to_erase, int key) {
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
// same number of iterations (threads past n join in with no operation).

// One thread per old slot. Live entries are reinserted into the new array with the same
// probe order as insert (first window, then slot by slot); tombstones are dropped.
// Keys are distinct, so a plain CAS-on-empty is enough.
__global__ void rehash_kernel(GpuLFWHashTable t, packed_type* new_slots, int new_mask) {
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < t.capacity; s += gridDim.x * blockDim.x) {
        packed_type e = t.slots[s];
        int k = unpack_key(e);
        if (k == kEmptyKey || k == kTombstone)
            continue;
        int slot = first_window(k, new_mask);
        while (atomicCAS(&new_slots[slot], kEmptyPair, e) != kEmptyPair)
            slot = (slot + 1) & new_mask;
    }
}

void resize(GpuLFWHashTable& t, int new_capacity) {
    packed_type* ns;
    cudaMalloc(&ns, new_capacity * sizeof(packed_type));
    cudaMemset(ns, 0xFF, new_capacity * sizeof(packed_type));   // all kEmptyPair
    rehash_kernel<<<(t.capacity + 255) / 256, 256>>>(t, ns, new_capacity - 1);
    cudaFree(t.slots);
    t.slots = ns;
    t.capacity = new_capacity;
    t.mask = new_capacity - 1;
    cudaMemcpy(t.used, t.size, sizeof(int), cudaMemcpyDeviceToDevice);   // tombstones gone
}

__global__ void insert_kernel(GpuLFWHashTable t, const int* k, const int* v, int n) {
    tile_type tile = cg::tiled_partition<kTile>(cg::this_thread_block());
    for (int base = blockIdx.x * blockDim.x; base < n; base += gridDim.x * blockDim.x) {
        int i = base + threadIdx.x;
        bool has = i < n;
        bool claimed;
        bool added = cooperative_insert(tile, t, has, has ? k[i] : 0, has ? v[i] : 0, &claimed);
        warp_count(t.size, added, +1);
        warp_count(t.used, claimed, +1);
    }
}

void table_insert(GpuLFWHashTable& t, const int* k, const int* v, int n) {
    int used, size;
    cudaMemcpy(&used, t.used, sizeof(int), cudaMemcpyDeviceToHost);   // waits for earlier kernels
    cudaMemcpy(&size, t.size, sizeof(int), cudaMemcpyDeviceToHost);

    // Largest possible slot use after this batch: assume every key takes a new slot.
    // Grow in advance so probing never runs into a full table.
    if ((double)(used + (long long)n) > MAX_LOAD * t.capacity) {
        long long cap = t.capacity;
        while ((double)(size + (long long)n) > MAX_LOAD * cap)
            cap *= 2;   // tombstones are dropped
        resize(t, (int)cap);
    }

    insert_kernel<<<(n + 255) / 256, 256>>>(t, k, v, n);
}

// out[i]   = value of k[i] (left unchanged if absent)
// found[i] = 1 if k[i] is in the table, else 0
__global__ void find_kernel(GpuLFWHashTable t, const int* k, int* out, int* found, int n) {
    tile_type tile = cg::tiled_partition<kTile>(cg::this_thread_block());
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
__global__ void erase_kernel(GpuLFWHashTable t, const int* k, int* erased, int n) {
    tile_type tile = cg::tiled_partition<kTile>(cg::this_thread_block());
    for (int base = blockIdx.x * blockDim.x; base < n; base += gridDim.x * blockDim.x) {
        int i = base + threadIdx.x;
        bool has = i < n;
        bool e = cooperative_erase(tile, t, has, has ? k[i] : 0);
        warp_count(t.size, e, -1);
        if (has && erased)
            erased[i] = e;
    }
}

