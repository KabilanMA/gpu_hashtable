#pragma once
#include <cassert>
#include <cuda/atomic>
#include <cuda.h>
#include <cuda_runtime.h>
#include "../common/probes.cuh"

// probe counting (-DCOUNT_PROBES): one probe = one slot loaded; one retry = a failed CAS
// that is repeated (or an erase that lost its slot and searches on)
#define PROBE_UNIT "slot"

using packed_type = unsigned long long;

// Slot = packed (key, value). The key says what the slot is:
//   kEmptyKey  : never used; ends every probe sequence
//   kTombstone : held a key that was erased; probing continues past it
constexpr int kEmptyKey = -1;
constexpr int kTombstone = -2;
constexpr unsigned long long kEmptyPair = 0xffffffffffffffffull;
constexpr unsigned long long kTombstonePair = ((unsigned long long)(unsigned)kTombstone << 32);
constexpr double MAX_LOAD = 0.5; // grow when used slots / capacity would exceed this

__host__ __device__ inline packed_type pack(int key, int val)
{
    return ((packed_type)(unsigned)key << 32) | (unsigned)val;
}

__host__ __device__ inline int unpack_key(packed_type p) { return (int)(unsigned)(p >> 32); }
__host__ __device__ inline int unpack_val(packed_type p) { return (int)(unsigned)p; }

struct GpuLFTHashTable
{
    int capacity;       // number of slots, power of 2, grows
    int mask;           // capacity - 1
    packed_type *slots; // [capacity] packed (key, value); kEmptyPair = unused
    int *size;          // [1] live keys
    int *used;          // [1] slots ever claimed (live + tombstones); drives resize
};

GpuLFTHashTable make_table(int capacity)
{
    assert(capacity > 0 && (capacity & (capacity - 1)) == 0);

    GpuLFTHashTable t{};
    t.capacity = capacity;
    t.mask = capacity - 1;

    cudaMalloc(&t.slots, capacity * sizeof(packed_type));
    cudaMalloc(&t.size, sizeof(int));
    cudaMalloc(&t.used, sizeof(int));

    cudaMemset(t.slots, 0xFF, capacity * sizeof(packed_type)); // all kEmptyPair
    cudaMemset(t.size, 0, sizeof(int));
    cudaMemset(t.used, 0, sizeof(int));
    return t;
}

void free_table(GpuLFTHashTable &t)
{
    cudaFree(t.slots);
    cudaFree(t.size);
    cudaFree(t.used);
}

__device__ inline packed_type load_slot(packed_type *p)
{
    return cuda::atomic_ref<packed_type, cuda::thread_scope_device>(*p).load(cuda::memory_order_relaxed);
}

__device__ int hash_int(int k)
{
    unsigned x = k;
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    return (int)x;
}

__device__ void warp_count(int *counter, bool flag, int sign)
{
    unsigned active = __activemask();
    unsigned votes = __ballot_sync(active, flag);
    if (votes && (threadIdx.x & 31) == __ffs(active) - 1) // lowest active lane
        atomicAdd(counter, sign * __popc(votes));
}

__device__ bool insert(GpuLFTHashTable t, int key, int val, bool *claimed)
{
    int slot = hash_int(key) & t.mask;
    int probes = 0;
    bool done = false;
    bool inserted = false;
    packed_type desired = pack(key, val);
    PROBE_DECL;
    packed_type cur = load_slot(&t.slots[slot]);
    PROBE(1);
    *claimed = false;

    while (!done)
    {
        int k = unpack_key(cur);
        if (k == kEmptyKey)
        {
            packed_type prev = atomicCAS(&t.slots[slot], kEmptyPair, desired);
            if (prev == kEmptyPair)
            {
                *claimed = true;
                inserted = true;
                done = true;
            }
            else
            {
                cur = prev;
                RETRY();
            }
        }
        else if (k == key)
        {
            packed_type prev = atomicCAS(&t.slots[slot], cur, desired);
            if (prev == cur || unpack_key(prev) == key)
            {
                done = true;
            }
            else
            {
                cur = prev;
                RETRY();
            }
        }
        else
        {
            slot = (slot + 1) & t.mask;
            probes++;
            if (probes == t.capacity)
                done = true;
            else
            {
                cur = load_slot(&t.slots[slot]);
                PROBE(1);
            }
        }
    }
    PROBE_COMMIT(true);
    return inserted;
}

__device__ bool find(GpuLFTHashTable t, int key, int *out)
{
    int slot = hash_int(key) & t.mask;
    int probes = 0;
    bool done = false;
    bool found = false;
    PROBE_DECL;

    while (!done)
    {
        packed_type cur = load_slot(&t.slots[slot]);
        PROBE(1);
        int k = unpack_key(cur);
        if (k == key)
        {
            *out = unpack_val(cur);
            found = true;
            done = true;
        }
        else if (k == kEmptyKey)
        {
            done = true; // end of the probe sequence: absent
        }
        else
        {
            slot = (slot + 1) & t.mask;
            probes++;
            if (probes == t.capacity)
                done = true;
        }
    }
    PROBE_COMMIT(true);
    return found;
}

__device__ bool erase(GpuLFTHashTable t, int key)
{
    int slot = hash_int(key) & t.mask;
    int probes = 0;
    bool done = false;
    bool erased = false;
    PROBE_DECL;

    while (!done)
    {
        bool present = false;
        packed_type cur = 0;
        bool searching = true;
        while (searching)
        {
            cur = load_slot(&t.slots[slot]);
            PROBE(1);
            int k = unpack_key(cur);
            if (k == key)
            {
                present = true;
                searching = false;
            }
            else if (k == kEmptyKey)
            {
                searching = false;
            }
            else
            {
                slot = (slot + 1) & t.mask;
                probes++;
                if (probes == t.capacity)
                    searching = false;
            }
        }

        // CAS (key, v) -> (kTombstone, 0).
        bool lost = false;
        while (present && !erased && !lost)
        {
            packed_type prev = atomicCAS(&t.slots[slot], cur, kTombstonePair);
            if (prev == cur)
                erased = true;
            else if (unpack_key(prev) == key)
            {
                cur = prev;
                RETRY();
            }
            else
            {
                lost = true;
                RETRY();
            }
        }

        if (lost)
        {
            slot = (slot + 1) & t.mask;
            probes++;
            done = (probes == t.capacity);
        }
        else
        {
            done = true;
        }
    }
    PROBE_COMMIT(true);
    return erased;
}

__global__ void rehash_kernel(GpuLFTHashTable t, packed_type *new_slots, int new_mask)
{
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < t.capacity; s += gridDim.x * blockDim.x)
    {
        packed_type e = t.slots[s];
        int k = unpack_key(e);
        if (k == kEmptyKey || k == kTombstone)
            continue;
        int slot = hash_int(k) & new_mask;
        while (atomicCAS(&new_slots[slot], kEmptyPair, e) != kEmptyPair)
            slot = (slot + 1) & new_mask;
    }
}

void resize(GpuLFTHashTable &t, int new_capacity)
{
    packed_type *ns;
    cudaMalloc(&ns, new_capacity * sizeof(packed_type));
    cudaMemset(ns, 0xFF, new_capacity * sizeof(packed_type)); // all kEmptyPair
    rehash_kernel<<<(t.capacity + 255) / 256, 256>>>(t, ns, new_capacity - 1);
    cudaFree(t.slots);
    t.slots = ns;
    t.capacity = new_capacity;
    t.mask = new_capacity - 1;
    cudaMemcpy(t.used, t.size, sizeof(int), cudaMemcpyDeviceToDevice); // tombstones gone
}

__global__ void insert_kernel(GpuLFTHashTable t, const int *k, const int *v, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
        bool claimed;
        bool added = insert(t, k[i], v[i], &claimed);
        warp_count(t.size, added, +1);
        warp_count(t.used, claimed, +1);
    }
}

void table_insert(GpuLFTHashTable &t, const int *k, const int *v, int n)
{
    int used, size;
    cudaMemcpy(&used, t.used, sizeof(int), cudaMemcpyDeviceToHost); // waits for earlier kernels
    cudaMemcpy(&size, t.size, sizeof(int), cudaMemcpyDeviceToHost);

    // Largest possible slot use after this batch: assume every key takes a new slot.
    // Grow in advance so probing never runs into a full table.
    if ((double)(used + (long long)n) > MAX_LOAD * t.capacity)
    {
        long long cap = t.capacity;
        while ((double)(size + (long long)n) > MAX_LOAD * cap)
            cap *= 2; // tombstones are dropped
        resize(t, (int)cap);
    }

    insert_kernel<<<(n + 255) / 256, 256>>>(t, k, v, n);
}

__global__ void find_kernel(GpuLFTHashTable t, const int *k, int *out, int *found, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        found[i] = find(t, k[i], &out[i]);
}

__global__ void erase_kernel(GpuLFTHashTable t, const int *k, int *erased, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
        bool e = erase(t, k[i]);
        warp_count(t.size, e, -1);
        if (erased)
            erased[i] = e;
    }
}
