// Per-operation benchmark: lock_free/bc_warp.cuh (bucketed cuckoo hashing, one tile per
// operation): insert and find tests only (no erase, no mixed runs). The table plugs in
// through bench/adapters/bc_warp.cuh; the driver is bench_common.cuh. Build with
// -DBC_BUCKET=8 or -DBC_MAX_LOAD=0.9 to vary it.
#include "adapters/bc_warp.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<BucketedCuckooWarp>(parse_args(argc, argv));
    return 0;
}
