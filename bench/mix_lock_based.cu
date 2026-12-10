#include "adapters/lock_based.cuh"
#include "mix_common.cuh"

int main(int argc, char** argv) { return run_mixed<LockChain>(argc, argv); }
