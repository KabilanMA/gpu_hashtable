#include <cuda/atomic>
#include <cuda.h>
#include <cuda_runtime.h>

using lock_ref = cuda::atomic_ref<int, cuda::thread_scope_device>;

struct GpuLHashTable {
    int num_buckets;    // power of 2
    int mask;           // num_buckets-1
    int* locks;         // [number_buckets] 0=free, 1=held
                        // a lock for each bucket.
    int* heads;         // [num_buckets] first node index, -1=empty

    // node pool
    int capacity;
    int* keys;          // [capacity]
    int* vals;          // [capacity]
    int* next;          // [capacity] next node index, -1 = end
    int* pool_top;       // [1] next unused node
};

GpuLHashTable make_table(int num_buckets, int capacity) {
    GpuLHashTable t{num_buckets, num_buckets-1};
    cudaMalloc(&t.locks, num_buckets * sizeof(int));
    cudaMalloc(&t.heads, num_buckets * sizeof(int));
    cudaMalloc(&t.keys, capacity * sizeof(int));
    cudaMalloc(&t.vals, capacity * sizeof(int));
    cudaMalloc(&t.next, capacity * sizeof(int));
    cudaMalloc(&t.pool_top, sizeof(int));
    t.capacity = capacity;
    cudaMemset(t.locks, 0, num_buckets*sizeof(int));    // all unlocked
    cudaMemset(t.heads, 0xFF, num_buckets*sizeof(int));  // all -1; empty table
    cudaMemset(t.pool_top, 0, sizeof(int));
    return t;
}

__device__ bool try_lock(int* l) {
    int expected = 0;
    return lock_ref(*l).compare_exchange_strong(expected, 1, cuda::memory_order_acquire, cuda::memory_order_relaxed);
}

__device__ void unlock(int* l) {
    lock_ref(*l).store(0, cuda::memory_order_release);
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

// return true if the key was new, false if it existed (value overwritten)
__device__ bool insert(GpuLHashTable t, int key, int val) {
    int b = hash_int(key) & t.mask;
    bool done = false;
    bool inserted = false;
    while (!done) {
        if (try_lock(&t.locks[b])) {
            // CS
            int n = t.heads[b];
            while (n != -1 && t.keys[n] != key) { // check if the key already exists in the bucket
                n = t.next[n];
            }
            if (n != -1) {
                t.vals[n] = val;                // update in place
            } else {
                int fresh = atomicAdd(t.pool_top, 1);    // allocate from the pool
                if (fresh < t.capacity) {
                    t.keys[fresh] = key;
                    t.vals[fresh] = val;
                    t.next[fresh] = t.heads[b];     // push at the head of the chain
                    t.heads[b] = fresh;
                    inserted = true;
                } else {
                    // pool full: insert dropped. Host sees pool_top > capacity after the kernel.
                }
            }
            unlock(&t.locks[b]);
            done = true;
        }
    }
    return inserted;
}

__device__ bool find(GpuLHashTable t, int key, int* out) {
    int b = hash_int(key) & t.mask;
    bool done = false;
    bool found = false;
    while (!done) {
        if (try_lock(&t.locks[b])) {
            for (int n = t.heads[b]; n != -1; n = t.next[n]) {
                if (t.keys[n] == key) {
                    *out = t.vals[n];
                    found = true;
                    break;
                }
            }
            unlock(&t.locks[b]);
            done = true;
        }
    }
    return found;
}

__device__ bool erase(GpuLHashTable t, int key) {
    int b = hash_int(key) & t.mask;
    bool done = false;
    bool erased = false;
    while(!done) {
        if (try_lock(&t.locks[b])) {
            int* link = &t.heads[b];
            while (*link != -1 && t.keys[*link] != key) {
                link = &t.next[*link];
            }
            if (*link != -1) {
                *link = t.next[*link];
                erased = true;
            }
            unlock(&t.locks[b]);
            done = true;
        }
    }
    return erased;
}

__global__ void insert_kernel(GpuLHashTable t, const int* k, const int* v, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i+= gridDim.x * blockDim.x)
        insert(t, k[i], v[i]);
}
/**
 * 
 */
// insert_kernel<<<(n + 255) / 256, 256>>>(table, d_keys, d_vals, n);
// gridDim.x = n+255/256    how many blocks are there in the grid
// blockDim.x = 256         how many threads are there in one block
// blockIdx.x = any grid-level ID for the block (0....)
// threadIdx.x = any block-level ID for the thread (0....)

// out[i]   = value of k[i] (left unchanged if absent)
// found[i] = 1 if k[i] is in the table, else 0
__global__ void find_kernel(GpuLHashTable t, const int* k, int* out, int* found, int n) {
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i+= gridDim.x*blockDim.x)
        found[i] = find(t, k[i], &out[i]);
}

// erased[i] = 1 if k[i] was present and removed (pass nullptr if you don't need it)
__global__ void erase_kernel(GpuLHashTable t, const int* k, int* erased, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        bool e = erase(t, k[i]);
        if (erased) 
            erased[i] = e;
    }
}

// find_kernel <<<(n + 255) / 256, 256>>>(table, d_keys, d_out, d_found, n);
// erase_kernel<<<(n + 255) / 256, 256>>>(table, d_keys, d_erased, n);