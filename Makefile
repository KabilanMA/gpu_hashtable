# GPU hash table benchmarks.
#   make            build every bench/bench_*.cu (empty files are skipped)
#   make run        run them all (results appended to results.csv)
#   make run N=16777216 REPS=10
#   make clean      remove binaries (keeps results.csv)
#   make sweep      run every GPU bench on 2, 4, ... SMs (results appended to sm_sweep.csv)
#   make sweep SMS="8 32 142" N=1048576
#   make cpu_sweep  run every CPU bench on 1, 2, ... threads (results appended to cpu_sweep.csv)
#   make cpu_sweep THREADS="1 8 64"
#   make mixed      concurrent find/insert/erase mixes (bench/mix_*; results appended to mixed.csv)
#   make mixed MIXES="90,5,5 50,25,25" PREFILL=1048576
#   make mixed_batch  one mix (MIX=50,25,25) over batch sizes BATCHES
#
# bench/bench_X.cu builds ./bench_X. To add a table, write a bench file with
# an adapter (see bench/bench_common.cuh); it is picked up automatically.
# bench/bench_X.cpp (host-only CPU tables) builds ./bench_X with $(CXX).

NVCC ?= nvcc
ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
ifeq ($(ARCH),)
ARCH := 80
endif
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_$(ARCH) -lineinfo
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -pthread

CUCO_DIR := third_party/cuCollections
CCCL_DIR := third_party/cccl
CUCO_FLAGS := --expt-extended-lambda --expt-relaxed-constexpr \
              -I$(CUCO_DIR)/include \
              -I$(CCCL_DIR)/libcudacxx/include -I$(CCCL_DIR)/cub -I$(CCCL_DIR)/thrust

N    ?= 4194304
REPS ?= 5
HOT  ?= 1024
SMS  ?= 2 4 8 16 32 64 96 128 142
THREADS ?= 1 2 4 8 16 32 48 64
PREFILL ?= 4194304
MIXES   ?= 100,0,0 90,10,0 75,25,0 50,50,0 25,75,0 0,100,0 90,5,5 50,25,25 0,50,50
MIX     ?= 50,25,25
BATCHES ?= 1024 4096 16384 65536 262144 1048576 4194304

SOURCES := $(shell find bench -maxdepth 1 -name 'bench_*.cu' -size +0)
CPU_SOURCES := $(shell find bench -maxdepth 1 -name 'bench_*.cpp' -size +0)
GPU_BENCHES := $(patsubst bench/%.cu,%,$(SOURCES))
CPU_BENCHES := $(patsubst bench/%.cpp,%,$(CPU_SOURCES))
BENCHES := $(GPU_BENCHES) $(CPU_BENCHES)
# mixed-operation benchmarks: bench/mix_X.cu or bench/mix_X.cpp -> ./mix_X
MIX_BENCHES := $(patsubst bench/%.cu,%,$(wildcard bench/mix_*.cu)) \
               $(patsubst bench/%.cpp,%,$(wildcard bench/mix_*.cpp))
HEADERS := bench/bench_common.cuh $(wildcard lock_based/*.cuh lock_based/*.hpp lock_free/*.cuh lock_free/*.hpp)
CPU_HEADERS := $(wildcard cpu/*.hpp)

all: $(BENCHES) $(MIX_BENCHES)

bench_cuco bench_cuco_dynamic: NVCCFLAGS += $(CUCO_FLAGS)

bench_%: bench/bench_%.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $< -o $@ -lcuda

bench_%: bench/bench_%.cpp $(CPU_HEADERS)
	$(CXX) $(CXXFLAGS) $< -o $@

mix_%: bench/mix_%.cu bench/mix_workload.hpp $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $< -o $@ -lcuda

mix_%: bench/mix_%.cpp bench/mix_workload.hpp $(CPU_HEADERS)
	$(CXX) $(CXXFLAGS) $< -o $@

run: all
	@for b in $(BENCHES); do ./$$b --n $(N) --reps $(REPS) --hot $(HOT); echo; done

sweep: $(GPU_BENCHES)
	@for b in $(GPU_BENCHES); do for s in $(SMS); do \
	    ./$$b --n $(N) --reps $(REPS) --hot $(HOT) --sms $$s || exit 1; echo; done; done

cpu_sweep: $(CPU_BENCHES)
	@for b in $(CPU_BENCHES); do for t in $(THREADS); do \
	    ./$$b --n $(N) --reps $(REPS) --hot $(HOT) --threads $$t || exit 1; echo; done; done

mixed: $(MIX_BENCHES)
	@for b in $(MIX_BENCHES); do for m in $(MIXES); do \
	    ./$$b --prefill $(PREFILL) --n $(N) --reps $(REPS) --mix $$m || exit 1; done; done

mixed_batch: $(MIX_BENCHES)
	@for b in $(MIX_BENCHES); do for s in $(BATCHES); do \
	    ./$$b --prefill $(PREFILL) --n $(N) --reps $(REPS) --mix $(MIX) --batch $$s || exit 1; done; done

clean:
	rm -f $(BENCHES) $(MIX_BENCHES)

.PHONY: all run sweep cpu_sweep mixed mixed_batch clean
