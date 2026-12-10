#include <cuda/atomic>
#include <cuda.h>
#include <cuda_runtime.h>
#include "../common/probes.cuh"

constexpr int MAX_AVG_CHAIN = 4;

// probe counting (-DCOUNT_PROBES): one probe = the bucket head read, or one chain node
// examined; one retry = a failed try_lock
#define PROBE_UNIT "bucket head or chain node"

using lock_ref = cuda::atomic_ref<int, cuda::thread_scope_device>;

struct GpuLHashTable {
    int num_buckets;    // power of 2, grows
    int mask;           // num_buckets-1
    int num_locks;      // L: power of 2, fixed, L <= num_buckets
    int lock_mask;      // L-1
    int* locks;         // [L] 0=free, 1=held
    int* heads;         // [num_buckets] first node index, -1=empty
    int* size;          // [1] live keys (book's setSize)

    // node pool
    int capacity;
    int* keys;          // [capacity]
    int* vals;          // [capacity]
    int* next;          // [capacity] next node index, -1 = end
    int* pool_top;       // [1] next unused node
};

GpuLHashTable make_table(int num_buckets, int num_locks, int capacity) {
    // striping is only correct if every key in a bucket maps to the same lock
    assert((num_buckets & (num_buckets - 1)) == 0);
    assert((num_locks & (num_locks - 1)) == 0 && num_locks <= num_buckets);

    GpuLHashTable t{};
    t.num_buckets = num_buckets;
    t.mask = num_buckets - 1;
    t.num_locks = num_locks;
    t.lock_mask = num_locks - 1;
    t.capacity = capacity;

    cudaMalloc(&t.locks, num_locks * sizeof(int));
    cudaMalloc(&t.heads, num_buckets * sizeof(int));
    cudaMalloc(&t.size, sizeof(int));
    cudaMalloc(&t.keys, capacity * sizeof(int));
    cudaMalloc(&t.vals, capacity * sizeof(int));
    cudaMalloc(&t.next, capacity * sizeof(int));
    cudaMalloc(&t.pool_top, sizeof(int));

    cudaMemset(t.locks, 0, num_locks*sizeof(int));    // all unlocked
    cudaMemset(t.heads, 0xFF, num_buckets * sizeof(int));  // all -1; empty table
    cudaMemset(t.size, 0, sizeof(int));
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
    int h = hash_int(key);
    int b = h & t.mask;         // bucket: changes when the table grows
    int l = h & t.lock_mask;    // lock: never changes
    bool done = false;
    bool inserted = false;
    PROBE_DECL;
    while (!done) {
        if (try_lock(&t.locks[l])) {
            // CS
            int n = t.heads[b];
            PROBE(1);
            bool hit = false;
            while (n != -1 && !hit) {          // check if the key already exists in the bucket
                PROBE(1);
                if (t.keys[n] == key)
                    hit = true;
                else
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
            unlock(&t.locks[l]);
            done = true;
        } else {
            RETRY();
        }
    }
    PROBE_COMMIT(true);
    return inserted;
}

__device__ bool find(GpuLHashTable t, int key, int* out) {
    int h = hash_int(key);
    int b = h & t.mask;
    int l = h & t.lock_mask;
    bool done = false;
    bool found = false;
    PROBE_DECL;
    while (!done) {
        if (try_lock(&t.locks[l])) {
            int n = t.heads[b];
            PROBE(1);
            while (n != -1 && !found) {
                PROBE(1);
                if (t.keys[n] == key) {
                    *out = t.vals[n];
                    found = true;
                } else {
                    n = t.next[n];
                }
            }
            unlock(&t.locks[l]);
            done = true;
        } else {
            RETRY();
        }
    }
    PROBE_COMMIT(true);
    return found;
}

__device__ bool erase(GpuLHashTable t, int key) {
    int h = hash_int(key);
    int b = h & t.mask;
    int l = h & t.lock_mask;
    bool done = false;
    bool erased = false;
    PROBE_DECL;
    while(!done) {
        if (try_lock(&t.locks[l])) {
            int* link = &t.heads[b];
            PROBE(1);
            bool hit = false;
            while (*link != -1 && !hit) {
                PROBE(1);
                if (t.keys[*link] == key)
                    hit = true;
                else
                    link = &t.next[*link];
            }
            if (*link != -1) {
                *link = t.next[*link];
                erased = true;
            }
            unlock(&t.locks[l]);
            done = true;
        } else {
            RETRY();
        }
    }
    PROBE_COMMIT(true);
    return erased;
}

__device__ void warp_count(int* counter, bool flag, int sign) {
    unsigned active = __activemask();
    unsigned votes = __ballot_sync(active, flag);
    if (votes && (threadIdx.x & 31) == __ffs(active) - 1)   // lowest active lane
        atomicAdd(counter, sign * __popc(votes));
}

// One thread per old bucket. Old bucket b splits only into new buckets b and
// b + old_num_buckets, and no other thread writes those two, so no locks are needed.
// Nodes are relinked, not copied: the node pool is untouched.
__global__ void rehash_kernel(GpuLHashTable t, int* new_heads, int new_mask) {
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < t.num_buckets; b+= gridDim.x*blockDim.x) {
        int n = t.heads[b];
        while (n != -1) {
            int nx = t.next[n];
            int nb = hash_int(t.keys[n]) & new_mask;
            t.next[n] = new_heads[nb];
            new_heads[nb] = n;
            n = nx;
        }
    }
}

void resize(GpuLHashTable& t) {               // book's resize()
    int nb = 2 * t.num_buckets;
    int* nh;
    cudaMalloc(&nh, nb * sizeof(int));
    cudaMemset(nh, 0xFF, nb * sizeof(int));
    rehash_kernel<<<(t.num_buckets + 255) / 256, 256>>>(t, nh, nb - 1);
    cudaFree(t.heads);
    t.heads = nh; t.num_buckets = nb; t.mask = nb - 1;
    // locks, num_locks, lock_mask: unchanged. This is what makes it "striped".
}

__global__ void insert_kernel(GpuLHashTable t, const int* k, const int* v, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i+= gridDim.x * blockDim.x)
        warp_count(t.size, insert(t, k[i], v[i]), +1);
}
/**
 * 
 */
// insert_kernel<<<(n + 255) / 256, 256>>>(table, d_keys, d_vals, n);
// gridDim.x = n+255/256    how many blocks are there in the grid
// blockDim.x = 256         how many threads are there in one block
// blockIdx.x = any grid-level ID for the block (0....)
// threadIdx.x = any block-level ID for the thread (0....)

void table_insert(GpuLHashTable& t, const int* k, const int* v, int n) {
    int size;
    cudaMemcpy(&size, t.size, sizeof(int), cudaMemcpyDeviceToHost);   // waits for earlier kernels

    // Largest possible size after this batch: assume every key is new,
    // but the table can never hold more keys than the node pool has nodes.
    long long expected = (long long)size + n;
    if (expected > t.capacity) expected = t.capacity;

    while (expected / t.num_buckets > MAX_AVG_CHAIN)    // book's policy(), applied in advance
        resize(t);

    insert_kernel<<<(n + 255) / 256, 256>>>(t, k, v, n);
}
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
        warp_count(t.size, e, -1);
        if (erased) 
            erased[i] = e;
    }
}

// find_kernel <<<(n + 255) / 256, 256>>>(table, d_keys, d_out, d_found, n);
// erase_kernel<<<(n + 255) / 256, 256>>>(table, d_keys, d_erased, n);