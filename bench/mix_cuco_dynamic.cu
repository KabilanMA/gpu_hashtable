#include "adapters/cuco.cuh"
#include "mix_common.cuh"

int main(int argc, char** argv) { return run_mixed<CucoDynamic>(argc, argv); }
