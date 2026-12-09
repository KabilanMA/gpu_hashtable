// Per-operation benchmark: SlabHash concurrent map (owensgroup/SlabHash, third_party/SlabHash).
// The table plugs in through bench/adapters/slabhash.cuh; the driver is bench_common.cuh.
// Build with -DSLAB_INSERT_DUP for SlabHash's duplicate-allowing insertPair (its paper's
// bulk build) and -DSLAB_EXPECTED_CHAIN=x to change the bucket count.
#include "adapters/slabhash.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<SlabHash>(parse_args(argc, argv));
    return 0;
}
