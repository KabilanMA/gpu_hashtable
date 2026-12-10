#include "adapters/open_addr.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<OpenAddr>(parse_args(argc, argv));
    return 0;
}
