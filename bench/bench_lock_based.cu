#include "adapters/lock_based.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<LockChain>(parse_args(argc, argv));
    return 0;
}
