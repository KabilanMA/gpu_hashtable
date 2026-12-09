// Mixed find/insert/erase benchmark: cuCollections dynamic_map. The table plugs in through
// bench/adapters/cuco.cuh; the driver is mix_common.cuh.
#include "adapters/cuco.cuh"
#include "mix_common.cuh"

int main(int argc, char** argv) { return run_mixed<CucoDynamic>(argc, argv); }
