#include "adapters/bc_warp.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<BucketedCuckooWarp>(parse_args(argc, argv));
    return 0;
}
