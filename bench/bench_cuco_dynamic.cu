// Per-operation benchmark: cuco::dynamic_map (NVIDIA cuCollections).
// The table plugs in through bench/adapters/cuco.cuh; the driver is bench_common.cuh.
#include "adapters/cuco.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<CucoDynamic>(parse_args(argc, argv));
    return 0;
}
