// Per-operation benchmark: lock_free/open_addressing_warp.cuh (lock-free linear probing,
// one tile per operation). The table plugs in through bench/adapters/open_addr_warp.cuh;
// the driver is bench_common.cuh. Build with -DOA_TILE=8 to change the tile size.
#include "adapters/open_addr_warp.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<OpenAddrWarp>(parse_args(argc, argv));
    return 0;
}
