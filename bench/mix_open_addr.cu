// Mixed find/insert/erase benchmark: lock_free/open_addressing_thread.cuh. The table plugs in through
// bench/adapters/open_addr.cuh; the driver is mix_common.cuh.
#include "adapters/open_addr.cuh"
#include "mix_common.cuh"

int main(int argc, char** argv) { return run_mixed<OpenAddr>(argc, argv); }
