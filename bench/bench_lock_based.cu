// Per-operation benchmark: lock_based/chain_hashtable.cuh (bucket locks + chaining).
// The table plugs in through bench/adapters/lock_based.cuh; the driver is bench_common.cuh.
#include "adapters/lock_based.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<LockChain>(parse_args(argc, argv));
    return 0;
}
