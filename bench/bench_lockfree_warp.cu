#include "adapters/open_addr_warp.cuh"
#include "bench_common.cuh"

int main(int argc, char** argv) {
    run_benchmark<OpenAddrWarp>(parse_args(argc, argv));
    return 0;
}
