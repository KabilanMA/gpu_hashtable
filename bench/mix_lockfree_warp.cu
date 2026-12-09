// Mixed find/insert/erase benchmark: lock_free/open_addressing_warp.cuh. The table plugs in through
// bench/adapters/open_addr_warp.cuh; the driver is mix_common.cuh.
#include "adapters/open_addr_warp.cuh"
#include "mix_common.cuh"

int main(int argc, char** argv) { return run_mixed<OpenAddrWarp>(argc, argv); }
