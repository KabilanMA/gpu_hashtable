// Per-operation benchmark: lock_free/open_addressing_thread.cuh (lock-free linear probing).
// The table plugs in through bench/adapters/open_addr.cuh; the driver is bench_common.cuh.
#include "adapters/open_addr.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<OpenAddr>(parse_args(argc, argv));
    return 0;
}
