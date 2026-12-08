// Lock-free open-addressing hash table, one thread per operation.
// Linear probing, modeled on SimpleGPUHashTable (src/linearprobing.cu).
//
// Same host/device API as lock_based/chain_hashtable.cuh:
//   make_table, insert/find/erase (device), table_insert, find_kernel, erase_kernel.
//
// Slot states (keys[] and vals[] are parallel arrays of `capacity` slots):
//   keys[s] == kEmpty                 : never used; ends every probe sequence
//   keys[s] == k, vals[s] != kEmpty   : k is present with value vals[s]
//   keys[s] == k, vals[s] == kEmpty   : k was erased (tombstone)
//
// As in SimpleGPUHashTable, a slot is claimed for a key with one CAS on keys[] and
// that key never moves or leaves its slot until the next resize. Erase only empties the
// value. That is what makes every operation lock-free:
//   - insert: CAS keys[s] from kEmpty to key; whoever owns the key then does
//             atomicExch on vals[s]. The old value says whether the key was new.
//   - find:   walk until the key or an empty slot.
//   - erase:  atomicExch(vals[s], kEmpty). The old value says whether it was present.
// Tombstones are dropped when the table is rebuilt by resize().
//
// Reserved: key -1 and value -1 (kEmpty). Bench keys are in [0, 2^31).
#pragma once
#include <cassert>
#include <cuda/atomic>
#include <cuda.h>
#include <cuda_runtime.h>

constexpr int kEmpty = -1;              // empty key slot / absent value
constexpr double MAX_LOAD = 0.5;        // grow when used slots / capacity would exceed this

struct GpuLFTHashTable {
    int capacity;       // number of slots, power of 2, grows
    int mask;           // capacity - 1
    int* keys;          // [capacity] kEmpty = unused slot
    int* vals;          // [capacity] kEmpty = no value (never set or erased)
    int* size;          // [1] live keys
    int* used;          // [1] slots with a key (live + tombstones); drives resize
};

GpuLFTHashTable make_table(int capacity) {
    assert(capacity > 0 && (capacity & (capacity - 1)) == 0);

    GpuLFTHashTable t{};
    t.capacity = capacity;
    t.mask = capacity - 1;

    cudaMalloc(&t.keys, capacity * sizeof(int));
    cudaMalloc(&t.vals, capacity * sizeof(int));
    cudaMalloc(&t.size, sizeof(int));
    cudaMalloc(&t.used, sizeof(int));

    cudaMemset(t.keys, 0xFF, capacity * sizeof(int));   // all kEmpty
    cudaMemset(t.vals, 0xFF, capacity * sizeof(int));   // all kEmpty
    cudaMemset(t.size, 0, sizeof(int));
    cudaMemset(t.used, 0, sizeof(int));
    return t;
}

void free_table(GpuLFTHashTable& t) {
    cudaFree(t.keys); cudaFree(t.vals);
    cudaFree(t.size); cudaFree(t.used);
}

__device__ int hash_int(int k) {
    // mix the bits; identify hashing clusters
    unsigned x = k;
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    return (int)x;
}

__device__ void warp_count(int* counter, bool flag, int sign) {
    unsigned active = __activemask();
    unsigned votes = __ballot_sync(active, flag);
    if (votes && (threadIdx.x & 31) == __ffs(active) - 1)   // lowest active lane
        atomicAdd(counter, sign * __popc(votes));
}

// Return true if the key was new (or had been erased), false if it existed (value
// overwritten) or the table is full (insert dropped).
// *claimed is set when this call took an empty slot (for the `used` count).
__device__ bool insert(GpuLFTHashTable t, int key, int val, bool* claimed) {
    int slot = hash_int(key) & t.mask;
    int probes = 0;
    bool done = false;
    bool inserted = false;
    *claimed = false;

    while (!done) {
        int prev = atomicCAS(&t.keys[slot], kEmpty, key);
        if (prev == kEmpty || prev == key) {
            *claimed = (prev == kEmpty);
            // atomicExch, not a plain store: of several concurrent inserts of the
            // same absent key, exactly one sees kEmpty and counts it as new.
            int old = atomicExch(&t.vals[slot], val);
            inserted = (old == kEmpty);
            done = true;
        } else {
            slot = (slot + 1) & t.mask;
            probes++;
            if (probes == t.capacity)   // table full: insert dropped
                done = true;
        }
    }
    return inserted;
}

__device__ bool find(GpuLFTHashTable t, int key, int* out) {
    int slot = hash_int(key) & t.mask;
    int probes = 0;
    bool done = false;
    bool found = false;

    while (!done) {
        int k = t.keys[slot];
        if (k == key) {
            int v = t.vals[slot];
            if (v != kEmpty) {          // kEmpty: erased (or insert not finished yet)
                *out = v;
                found = true;
            }
            done = true;
        } else if (k == kEmpty) {
            done = true;                // end of the probe sequence: absent
        } else {
            slot = (slot + 1) & t.mask;
            probes++;
            if (probes == t.capacity)
                done = true;
        }
    }
    return found;
}

__device__ bool erase(GpuLFTHashTable t, int key) {
    int slot = hash_int(key) & t.mask;
    int probes = 0;
    bool done = false;
    bool present = false;
    bool erased = false;

    while (!done) {
        int k = t.keys[slot];
        if (k == key) {
            present = true;
            done = true;
        } else if (k == kEmpty) {
            done = true;
        } else {
            slot = (slot + 1) & t.mask;
            probes++;
            if (probes == t.capacity)
                done = true;
        }
    }
    // Atomic after the loop, so the warp's lanes issue it together.
    // The key keeps its slot (tombstone); only the value goes.
    if (present)
        erased = (atomicExch(&t.vals[slot], kEmpty) != kEmpty);
    return erased;
}

// One thread per old slot. Live entries are reinserted into the new arrays; tombstones
// are dropped. Keys are distinct, so a plain CAS-on-empty is enough.
__global__ void rehash_kernel(GpuLFTHashTable t, int* new_keys, int* new_vals, int new_mask) {
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < t.capacity; s += gridDim.x * blockDim.x) {
        int k = t.keys[s];
        int v = t.vals[s];
        if (k == kEmpty || v == kEmpty) continue;
        int slot = hash_int(k) & new_mask;
        while (atomicCAS(&new_keys[slot], kEmpty, k) != kEmpty)
            slot = (slot + 1) & new_mask;
        new_vals[slot] = v;
    }
}

void resize(GpuLFTHashTable& t, int new_capacity) {
    int *nk, *nv;
    cudaMalloc(&nk, new_capacity * sizeof(int));
    cudaMalloc(&nv, new_capacity * sizeof(int));
    cudaMemset(nk, 0xFF, new_capacity * sizeof(int));
    cudaMemset(nv, 0xFF, new_capacity * sizeof(int));
    rehash_kernel<<<(t.capacity + 255) / 256, 256>>>(t, nk, nv, new_capacity - 1);
    cudaFree(t.keys); cudaFree(t.vals);
    t.keys = nk; t.vals = nv;
    t.capacity = new_capacity; t.mask = new_capacity - 1;
    cudaMemcpy(t.used, t.size, sizeof(int), cudaMemcpyDeviceToDevice);   // tombstones gone
}

__global__ void insert_kernel(GpuLFTHashTable t, const int* k, const int* v, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        bool claimed;
        bool added = insert(t, k[i], v[i], &claimed);
        warp_count(t.size, added, +1);
        warp_count(t.used, claimed, +1);
    }
}

// insert_kernel<<<(n + 255) / 256, 256>>>(table, d_keys, d_vals, n);
// gridDim.x = n+255/256    how many blocks are there in the grid
// blockDim.x = 256         how many threads are there in one block
// blockIdx.x = any grid-level ID for the block (0....)
// threadIdx.x = any block-level ID for the thread (0....)

void table_insert(GpuLFTHashTable& t, const int* k, const int* v, int n) {
    int used, size;
    cudaMemcpy(&used, t.used, sizeof(int), cudaMemcpyDeviceToHost);   // waits for earlier kernels
    cudaMemcpy(&size, t.size, sizeof(int), cudaMemcpyDeviceToHost);

    // Largest possible slot use after this batch: assume every key takes a new slot.
    // Grow in advance so probing never runs into a full table.
    if ((double)(used + (long long)n) > MAX_LOAD * t.capacity) {
        long long cap = t.capacity;
        while ((double)(size + (long long)n) > MAX_LOAD * cap) cap *= 2;   // tombstones are dropped
        resize(t, (int)cap);
    }

    insert_kernel<<<(n + 255) / 256, 256>>>(t, k, v, n);
}

// out[i]   = value of k[i] (left unchanged if absent)
// found[i] = 1 if k[i] is in the table, else 0
__global__ void find_kernel(GpuLFTHashTable t, const int* k, int* out, int* found, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        found[i] = find(t, k[i], &out[i]);
}

// erased[i] = 1 if k[i] was present and removed (pass nullptr if you don't need it)
__global__ void erase_kernel(GpuLFTHashTable t, const int* k, int* erased, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        bool e = erase(t, k[i]);
        warp_count(t.size, e, -1);
        if (erased)
            erased[i] = e;
    }
}

// find_kernel <<<(n + 255) / 256, 256>>>(table, d_keys, d_out, d_found, n);
// erase_kernel<<<(n + 255) / 256, 256>>>(table, d_keys, d_erased, n);
