// Mixed find/insert/erase benchmark: lock_based/chain_hashtable.cuh. The table plugs in through
// bench/adapters/lock_based.cuh; the driver is mix_common.cuh.
#include "adapters/lock_based.cuh"
#include "mix_common.cuh"

int main(int argc, char** argv) { return run_mixed<LockChain>(argc, argv); }
