#include "adapters/slabhash.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<SlabHash>(parse_args(argc, argv));
    return 0;
}
