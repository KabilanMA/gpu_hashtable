// slab_hash.cuh
#pragma once

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstddef>

namespace cg = cooperative_groups;

using key_type = uint32_t;
using value_type = uint32_t;
using packed_type = unsigned long long;

constexpr int SLAB_SIZE = 32;
constexpr int NO_SLAB = -1;
constexpr key_type EMPTY_KEY = UINT32_MAX;
constexpr packed_type EMPTY_PAIR = ~0ULL;

using tile_type = cg::thread_block_tile<SLAB_SIZE>;

template <typename T>
using device_atomic_ref = cuda::atomic_ref<T, cuda::thread_scope_device>;

struct pair_type {
    key_type key;
    value_type value;
};

struct alignas(8) Slab {
    packed_type entries[SLAB_SIZE];
    int next;
};

struct GpuSlabHashTable {
    int num_buckets = 0;
    int slab_capacity = 0;

    Slab* slabs = nullptr;

    // slabs[0 .. num_buckets-1] are the bucket heads.
    // Remaining slabs form the allocation pool.
    int* allocated = nullptr;  // 0 = available, 1 = allocated
};

__host__ __device__ inline packed_type pack(pair_type pair) {
    return (static_cast<packed_type>(pair.key) << 32) | pair.value;
}

__host__ __device__ inline pair_type unpack(packed_type bits) {
    return {
        static_cast<key_type>(bits >> 32),
        static_cast<value_type>(bits)
    };
}

__device__ inline uint32_t hash_key(uint32_t key) {
    key ^= key >> 16;
    key *= 0x7feb352du;
    key ^= key >> 15;
    key *= 0x846ca68bu;
    key ^= key >> 16;
    return key;
}

__device__ inline pair_type shuffle_pair(tile_type tile, pair_type pair, int source) {
    return {
        tile.shfl(pair.key, source),
        tile.shfl(pair.value, source)
    };
}

// -----------------------------------------------------------------------------
// Initialization and destruction
// -----------------------------------------------------------------------------

__global__ void initialize_slabs(GpuSlabHashTable table) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; i < static_cast<size_t>(table.slab_capacity); i += stride) {
        for (int slot = 0; slot < SLAB_SIZE; ++slot)
            table.slabs[i].entries[slot] = EMPTY_PAIR;

        table.slabs[i].next = NO_SLAB;
        table.allocated[i] = i < static_cast<size_t>(table.num_buckets);
    }
}

// Call with an unallocated table.
// slab_capacity includes the initial num_buckets head slabs.
inline cudaError_t make_table(GpuSlabHashTable& table, int num_buckets, int slab_capacity) {
    if (table.slabs != nullptr || table.allocated != nullptr)
        return cudaErrorInvalidValue;

    if (num_buckets <= 0 || slab_capacity < num_buckets)
        return cudaErrorInvalidValue;

    if (static_cast<size_t>(slab_capacity) > SIZE_MAX / sizeof(Slab))
        return cudaErrorInvalidValue;

    GpuSlabHashTable fresh{};
    fresh.num_buckets = num_buckets;
    fresh.slab_capacity = slab_capacity;

    cudaError_t error = cudaMalloc(
        reinterpret_cast<void**>(&fresh.slabs),
        static_cast<size_t>(slab_capacity) * sizeof(Slab)
    );

    if (error != cudaSuccess)
        return error;

    error = cudaMalloc(
        reinterpret_cast<void**>(&fresh.allocated),
        static_cast<size_t>(slab_capacity) * sizeof(int)
    );

    if (error != cudaSuccess) {
        cudaFree(fresh.slabs);
        return error;
    }

    initialize_slabs<<<256, 256>>>(fresh);
    error = cudaGetLastError();

    if (error == cudaSuccess)
        error = cudaDeviceSynchronize();

    if (error != cudaSuccess) {
        cudaFree(fresh.allocated);
        cudaFree(fresh.slabs);
        return error;
    }

    table = fresh;
    return cudaSuccess;
}

// All kernels using the table must have completed before this call.
inline cudaError_t free_table(GpuSlabHashTable& table) {
    cudaError_t first = cudaFree(table.slabs);
    cudaError_t second = cudaFree(table.allocated);

    table = {};
    return first != cudaSuccess ? first : second;
}

// -----------------------------------------------------------------------------
// Slab allocation
// -----------------------------------------------------------------------------

// Called by one elected lane.
//
// This allocator scans allocation flags. It is intentionally simple;
// a production allocator would avoid scanning the entire pool.
__device__ inline int allocate_slab(GpuSlabHashTable table) {
    for (int i = table.num_buckets; i < table.slab_capacity; ++i) {
        int expected = 0;

        if (device_atomic_ref<int>(table.allocated[i]).compare_exchange_strong(
                expected, 1,
                cuda::memory_order_acq_rel,
                cuda::memory_order_relaxed)) {
            return i;
        }
    }

    return NO_SLAB;
}

// Only unpublished slabs can be returned.
// Linked slabs are retained until free_table().
__device__ inline void release_unpublished_slab(GpuSlabHashTable table, int index) {
    device_atomic_ref<int>(table.allocated[index]).store(
        0, cuda::memory_order_release
    );
}

// -----------------------------------------------------------------------------
// Insert
// -----------------------------------------------------------------------------

// Every lane calls this with the SAME pair.
// Precondition: no duplicate insertion key exists or is being inserted.
__device__ inline bool insert(tile_type tile, GpuSlabHashTable table, pair_type pair) {
    if (pair.key == EMPTY_KEY)
        return false;

    int slab_id = hash_key(pair.key) % table.num_buckets;
    packed_type desired = pack(pair);

    while (true) {
        Slab& slab = table.slabs[slab_id];

        packed_type observed =
            device_atomic_ref<packed_type>(
                slab.entries[tile.thread_rank()]
            ).load(cuda::memory_order_relaxed);

        unsigned empty_mask = tile.ballot(observed == EMPTY_PAIR);

        if (empty_mask != 0) {
            int selected_lane = __ffs(empty_mask) - 1;
            int success = 0;

            if (tile.thread_rank() == selected_lane) {
                packed_type expected = EMPTY_PAIR;

                success = device_atomic_ref<packed_type>(
                    slab.entries[selected_lane]
                ).compare_exchange_strong(
                    expected, desired,
                    cuda::memory_order_relaxed,
                    cuda::memory_order_relaxed
                );
            }

            success = tile.shfl(success, selected_lane);

            if (success)
                return true;

            // Another warp claimed the slot. Inspect the slab again.
            continue;
        }

        // Lane 0 reads or extends the chain, then broadcasts the result.
        int next_id = NO_SLAB;

        if (tile.thread_rank() == 0) {
            next_id = device_atomic_ref<int>(slab.next).load(
                cuda::memory_order_acquire
            );

            if (next_id == NO_SLAB) {
                int fresh_id = allocate_slab(table);

                if (fresh_id != NO_SLAB) {
                    int expected = NO_SLAB;

                    bool linked = device_atomic_ref<int>(
                        slab.next
                    ).compare_exchange_strong(
                        expected, fresh_id,
                        cuda::memory_order_acq_rel,
                        cuda::memory_order_acquire
                    );

                    if (linked) {
                        next_id = fresh_id;
                    } else {
                        // Another warp linked a slab first.
                        next_id = expected;
                        release_unpublished_slab(table, fresh_id);
                    }
                } else {
                    // Another warp may have extended the chain
                    // while this warp scanned the allocation pool.
                    next_id = device_atomic_ref<int>(slab.next).load(
                        cuda::memory_order_acquire
                    );
                }
            }
        }

        next_id = tile.shfl(next_id, 0);

        if (next_id == NO_SLAB)
            return false;  // No slab obtained; the pair was not inserted.

        slab_id = next_id;
    }
}

// -----------------------------------------------------------------------------
// Lookup
// -----------------------------------------------------------------------------

// Every lane calls this with the SAME key.
// On success, every lane receives the value in out.
__device__ inline bool find(tile_type tile, GpuSlabHashTable table, key_type key, value_type& out) {
    if (key == EMPTY_KEY)
        return false;

    int slab_id = hash_key(key) % table.num_buckets;

    while (slab_id != NO_SLAB) {
        Slab& slab = table.slabs[slab_id];

        packed_type bits = device_atomic_ref<packed_type>(
            slab.entries[tile.thread_rank()]
        ).load(cuda::memory_order_relaxed);

        pair_type entry = unpack(bits);
        unsigned matches = tile.ballot(entry.key == key);

        if (matches != 0) {
            int matching_lane = __ffs(matches) - 1;
            out = tile.shfl(entry.value, matching_lane);
            return true;
        }

        int next_id = NO_SLAB;

        if (tile.thread_rank() == 0) {
            next_id = device_atomic_ref<int>(slab.next).load(
                cuda::memory_order_acquire
            );
        }

        slab_id = tile.shfl(next_id, 0);
    }

    return false;
}

// -----------------------------------------------------------------------------
// Delete
// -----------------------------------------------------------------------------

// Every lane calls this with the SAME key.
__device__ inline bool erase(tile_type tile, GpuSlabHashTable table, key_type key) {
    if (key == EMPTY_KEY)
        return false;

    int slab_id = hash_key(key) % table.num_buckets;

    while (slab_id != NO_SLAB) {
        Slab& slab = table.slabs[slab_id];

        packed_type observed = device_atomic_ref<packed_type>(
            slab.entries[tile.thread_rank()]
        ).load(cuda::memory_order_relaxed);

        unsigned matches = tile.ballot(unpack(observed).key == key);

        if (matches != 0) {
            int matching_lane = __ffs(matches) - 1;
            int success = 0;

            if (tile.thread_rank() == matching_lane) {
                packed_type expected = observed;

                success = device_atomic_ref<packed_type>(
                    slab.entries[matching_lane]
                ).compare_exchange_strong(
                    expected, EMPTY_PAIR,
                    cuda::memory_order_relaxed,
                    cuda::memory_order_relaxed
                );
            }

            success = tile.shfl(success, matching_lane);

            if (success)
                return true;

            // The observed entry changed. Inspect the slab again.
            continue;
        }

        int next_id = NO_SLAB;

        if (tile.thread_rank() == 0) {
            next_id = device_atomic_ref<int>(slab.next).load(
                cuda::memory_order_acquire
            );
        }

        slab_id = tile.shfl(next_id, 0);
    }

    return false;
}

// -----------------------------------------------------------------------------
// Batch kernel
// -----------------------------------------------------------------------------

enum class Operation : int {
    INSERT,
    FIND,
    ERASE
};

// Each warp handles one request.
//
// Input/output arrays are GPU arrays:
//   operations[i]  requested operation
//   keys[i]        input key
//   values[i]      input value for INSERT
//   out[i]         lookup value, valid when FIND succeeds
//   status[i]      1 = success/found/deleted, 0 = failure/absent
//
// All arrays must contain at least n entries.
__global__ void operation_kernel(
    GpuSlabHashTable table,
    const Operation* operations,
    const key_type* keys,
    const value_type* values,
    value_type* out,
    int* status,
    int n)
{
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<SLAB_SIZE>(block);

    size_t global_thread =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    size_t request = global_thread / SLAB_SIZE;

    // Uniform across a complete tile.
    if (request >= static_cast<size_t>(n))
        return;

    Operation operation = operations[request];
    key_type key = keys[request];

    bool success = false;
    value_type result = 0;

    switch (operation) {
        case Operation::INSERT:
            success = insert(tile, table, {key, values[request]});
            break;

        case Operation::FIND:
            success = find(tile, table, key, result);
            break;

        case Operation::ERASE:
            success = erase(tile, table, key);
            break;
    }

    if (tile.thread_rank() == 0) {
        status[request] = success;

        if (operation == Operation::FIND && success)
            out[request] = result;
    }
}

// Enqueues operations on the supplied stream.
// Check status[] after the kernel finishes for per-request results.
inline cudaError_t table_operations(
    GpuSlabHashTable table,
    const Operation* d_operations,
    const key_type* d_keys,
    const value_type* d_values,
    value_type* d_out,
    int* d_status,
    int n,
    cudaStream_t stream = nullptr)
{
    if (n < 0 || table.slabs == nullptr || table.num_buckets <= 0)
        return cudaErrorInvalidValue;

    if (n == 0)
        return cudaSuccess;

    constexpr int threads = 256;
    constexpr int requests_per_block = threads / SLAB_SIZE;

    int blocks = static_cast<int>(
        (static_cast<size_t>(n) + requests_per_block - 1) /
        requests_per_block
    );

    operation_kernel<<<blocks, threads, 0, stream>>>(
        table, d_operations, d_keys, d_values, d_out, d_status, n
    );

    return cudaGetLastError();
}