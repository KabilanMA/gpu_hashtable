// Mixed find/insert/erase benchmark: SlabHash concurrent map (one kernel per batch). The
// table plugs in through bench/adapters/slabhash.cuh; the driver is mix_common.cuh.
#include "adapters/slabhash.cuh"
#include "mix_common.cuh"

int main(int argc, char** argv) { return run_mixed<SlabHash>(argc, argv); }
