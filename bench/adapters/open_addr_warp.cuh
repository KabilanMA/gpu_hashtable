// Adapter for lock_free/open_addressing_warp.cuh (lock-free linear probing, one tile of
// kTile threads per operation), used by bench/bench_lockfree_warp.cu and
// bench/mix_lockfree_warp.cu. See bench/bench_common.cuh for the adapter interface;
// mixed() and size() are for the mixed benchmark (mix_common.cuh).
#pragma once
#include "../../lock_free/open_addressing_warp.cuh"
#include "../mix_workload.hpp"

// Initial capacity = nextpow2(n / MAX_LOAD) / START_DIV. Above 1, the table starts small
// and table_insert() grows it.
#ifndef START_DIV
#define START_DIV 1
#endif

// Each thread brings one op of any type; the tile serves them one by one (ballot work
// queue). res[i]: find -> found, insert -> key was new, erase -> erased.
__global__ void open_addr_warp_mixed_kernel(GpuLFWHashTable t, const int* op, const int* k,
                                            const int* v, int* res, int* out, int n) {
    tile_type tile = cg::tiled_partition<kTile>(cg::this_thread_block());
    for (int base = blockIdx.x * blockDim.x; base < n; base += gridDim.x * blockDim.x) {
        const int i = base + threadIdx.x;
        bool pending = i < n;
        const int my_op = pending ? op[i] : 0, my_k = pending ? k[i] : 0, my_v = pending ? v[i] : 0;
        bool r = false, claimed = false;
        while (unsigned work_queue = tile.ballot(pending)) {
            const int owner = __ffs(work_queue) - 1;
            const int o = tile.shfl(my_op, owner), key = tile.shfl(my_k, owner), val = tile.shfl(my_v, owner);
            bool rr, cc = false;
            int vv = 0;
            if (o == OP_FIND)        rr = find(tile, t, key, &vv);
            else if (o == OP_INSERT) rr = insert(tile, t, key, val, &cc);
            else                     rr = erase(tile, t, key);
            if (tile.thread_rank() == owner) {
                pending = false;
                r = rr;
                claimed = cc;
                if (o == OP_FIND && rr) out[i] = vv;
            }
        }
        if (i < n) res[i] = r;
        warp_count(t.size, i < n && my_op == OP_INSERT && r, +1);
        warp_count(t.size, i < n && my_op == OP_ERASE && r, -1);
        warp_count(t.used, claimed, +1);
    }
}

struct OpenAddrWarp {
    using table_t = GpuLFWHashTable;
    static const char* name() { return "open_addr_warp_lf"; }

    // smallest power of two with n keys at load factor <= MAX_LOAD (0.5)
    static table_t create(int n) {
        long long cap = 1;
        while (cap * MAX_LOAD < (n > 0 ? n : 1)) cap <<= 1;
        cap = cap / START_DIV > 0 ? cap / START_DIV : 1;
        return make_table((int)cap);
    }
    static void destroy(table_t& t) { free_table(t); }
    static void insert(table_t& t, const int* k, const int* v, int n) {
        table_insert(t, k, v, n);
    }
    static void find(table_t& t, const int* k, int* out, int* found, int n) {
        find_kernel<<<(n + 255) / 256, 256>>>(t, k, out, found, n);
    }
    static void erase(table_t& t, const int* k, int n) {
        erase_kernel<<<(n + 255) / 256, 256>>>(t, k, nullptr, n);
    }

    // mixed benchmark: all ops of a batch in one kernel
    static void mixed(table_t& t, const int* op, const int* k, const int* v, int* res,
                      int* out, int n) {
        open_addr_warp_mixed_kernel<<<(n + 255) / 256, 256>>>(t, op, k, v, res, out, n);
    }
    static long size(table_t& t) {
        int s = 0;
        cudaMemcpy(&s, t.size, sizeof(int), cudaMemcpyDeviceToHost);
        return s;
    }
};
