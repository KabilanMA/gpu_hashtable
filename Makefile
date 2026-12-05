# GPU hash table benchmarks.
#   make            build every bench/bench_*.cu (empty files are skipped)
#   make run        run them all (results appended to results.csv)
#   make run N=16777216 REPS=10
#   make clean      remove binaries (keeps results.csv)
#
# bench/bench_X.cu builds ./bench_X. To add a table, write a bench file with
# an adapter (see bench/bench_common.cuh); it is picked up automatically.

NVCC ?= nvcc
ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
ifeq ($(ARCH),)
ARCH := 80
endif
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_$(ARCH) -lineinfo

N    ?= 4194304
REPS ?= 5
HOT  ?= 1024

SOURCES := $(shell find bench -maxdepth 1 -name 'bench_*.cu' -size +0)
BENCHES := $(patsubst bench/%.cu,%,$(SOURCES))
HEADERS := bench/bench_common.cuh $(wildcard lock_based/*.cuh lock_based/*.hpp lock_free/*.cuh lock_free/*.hpp)

all: $(BENCHES)

bench_%: bench/bench_%.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $< -o $@

run: all
	@for b in $(BENCHES); do ./$$b --n $(N) --reps $(REPS) --hot $(HOT); echo; done

clean:
	rm -f $(BENCHES)

.PHONY: all run clean
