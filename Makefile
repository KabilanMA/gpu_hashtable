# GPU / CPU hash table benchmarks.
#
# Build
#   make              build every benchmark found in bench/ (see "Sources" below)
#   make clean        remove the binaries (keeps results)
#
# Evaluate (the tables in REPORT; results and plots go to $(RESULTS)/)
#   make eval         everything below, then the plots
#   make run          per-operation throughput: insert, find_hit, find_miss, erase, insert_hot
#                     -> results.csv
#   make sweep        GPU tables on 2, 4, ... SMs (CUDA green contexts) -> sm_sweep.csv
#   make cpu_sweep    CPU tables on 1, 2, ... threads -> cpu_sweep.csv
#   make mixed        concurrent find/insert mixes (MIXES; PREFILL keys, MIX_N ops)
#                     -> mixed.csv
#   make mixed_batch  one mix (MIX) over batch sizes (BATCHES) -> mixed.csv
#   make probes       average probes and retries per operation of the run tests, from
#                     ./probe_X (bench_X built with -DCOUNT_PROBES, untimed) -> probes.csv
#   make plots        all figures from the CSVs (needs matplotlib: PYTHON=/path/to/python)
#   make paper_figs   the report's figures (PDF) and results table -> $(FIGS)/
#   make list         which binaries are built and which are evaluated
# Results are appended (plots use the latest row of each configuration); start over
# with rm -r $(RESULTS). Examples:
#   make eval PYTHON=~/miniforge3/envs/FlexSpGEMM/bin/python
#   make run REPORT=all N=16777216 REPS=10
#   make sweep SMS="8 32 142"   make mixed MIXES="90,10,0 50,50,0" PREFILL=1048576
#
# Sources (picked up automatically; empty files are skipped)
#   bench/bench_X.cu / bench_X.cpp   per-operation benchmark -> ./bench_X (GPU / CPU)
#   bench/mix_X.cu   / mix_X.cpp     mixed benchmark         -> ./mix_X
#   bench/bench_X.cu with -DCOUNT_PROBES probe counts         -> ./probe_X (make probes)
# A GPU table plugs in through an adapter in bench/adapters/ (interface in
# bench/bench_common.cuh, mixed benchmark in bench/mix_common.cuh). Every .cu file gets
# the cuCollections and SlabHash include flags. A new table X is built by `make` and evaluated with
# REPORT="... X" (or REPORT=all).

NVCC ?= nvcc
ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
ifeq ($(ARCH),)
ARCH := 80
endif
CUCO_DIR := third_party/cuCollections
CCCL_DIR := third_party/cccl
CUCO_FLAGS := --expt-extended-lambda --expt-relaxed-constexpr \
              -I$(CUCO_DIR)/include \
              -I$(CCCL_DIR)/libcudacxx/include -I$(CCCL_DIR)/cub -I$(CCCL_DIR)/thrust
# SlabHash (owensgroup/SlabHash) and its SlabAlloc submodule, for bench/adapters/slabhash.cuh
SLAB_DIR   := third_party/SlabHash
SLAB_FLAGS := -I$(SLAB_DIR)/src -I$(SLAB_DIR)/SlabAlloc/src
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_$(ARCH) -lineinfo $(CUCO_FLAGS) $(SLAB_FLAGS)
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -pthread
PYTHON   ?= python3

# tables reported in the evaluation (X of bench/bench_X.* and bench/mix_X.*), or "all"
REPORT  ?= lock_based open_addr lockfree_warp bc_warp cuco_dynamic slab_hash cpu_lockfree
RESULTS ?= results
FIGS    ?= report/figures

N       ?= 4194304
REPS    ?= 5
HOT     ?= 1024
SMS     ?= 2 4 8 16 32 64 96 128 142
THREADS ?= 1 2 4 8 16 32 48 64
# mixed benchmark: pre-fill + all inserts stays <= 4M keys for every mix, so the
# power-of-two tables never double past the L2 cache mid-sweep (cuco sizes exactly)
PREFILL ?= 2097152
MIX_N   ?= 2097152
# find,insert,erase percentages; erase is left out of the mixed runs
MIXES   ?= 100,0,0 90,10,0 75,25,0 50,50,0 25,75,0 0,100,0
MIX     ?= 50,50,0
BATCHES ?= 1024 4096 16384 65536 262144 1048576 2097152

# ------------------------------------------------------------------ sources
nonempty = $(shell find bench -maxdepth 1 -name '$(1)' -size +0 | sort)
GPU_BENCH := $(patsubst bench/%.cu,%,$(call nonempty,bench_*.cu))
CPU_BENCH := $(patsubst bench/%.cpp,%,$(call nonempty,bench_*.cpp))
GPU_MIX   := $(patsubst bench/%.cu,%,$(call nonempty,mix_*.cu))
CPU_MIX   := $(patsubst bench/%.cpp,%,$(call nonempty,mix_*.cpp))
ALL_BINS  := $(GPU_BENCH) $(CPU_BENCH) $(GPU_MIX) $(CPU_MIX)

GPU_HEADERS := $(wildcard bench/*.cuh bench/*.hpp bench/adapters/*.cuh common/*.cuh \
                          lock_based/*.cuh lock_based/*.hpp lock_free/*.cuh lock_free/*.hpp)
CPU_HEADERS := $(wildcard bench/*.hpp cpu/*.hpp)

# the evaluated subset
ifeq ($(REPORT),all)
pick = $(1)
else
pick = $(filter $(addprefix $(2),$(REPORT)),$(1))
endif
R_GPU_BENCH := $(call pick,$(GPU_BENCH),bench_)
R_CPU_BENCH := $(call pick,$(CPU_BENCH),bench_)
R_MIX       := $(call pick,$(GPU_MIX) $(CPU_MIX),mix_)
# probe-counting builds of the GPU benchmarks (only built by `make probes`)
ALL_PROBE   := $(patsubst bench_%,probe_%,$(GPU_BENCH))
R_PROBE     := $(patsubst bench_%,probe_%,$(R_GPU_BENCH))

# ------------------------------------------------------------------ build
all: $(ALL_BINS)

bench_%: bench/bench_%.cu $(GPU_HEADERS)
	$(NVCC) $(NVCCFLAGS) $< -o $@ -lcuda

bench_%: bench/bench_%.cpp $(CPU_HEADERS)
	$(CXX) $(CXXFLAGS) $< -o $@

probe_%: bench/bench_%.cu $(GPU_HEADERS)
	$(NVCC) $(NVCCFLAGS) -DCOUNT_PROBES $< -o $@ -lcuda

mix_%: bench/mix_%.cu $(GPU_HEADERS)
	$(NVCC) $(NVCCFLAGS) $< -o $@ -lcuda

mix_%: bench/mix_%.cpp $(CPU_HEADERS)
	$(CXX) $(CXXFLAGS) $< -o $@

# ------------------------------------------------------------------ evaluation
$(RESULTS):
	mkdir -p $@

run: $(R_GPU_BENCH) $(R_CPU_BENCH) | $(RESULTS)
	@for b in $(R_GPU_BENCH) $(R_CPU_BENCH); do \
	    ./$$b --n $(N) --reps $(REPS) --hot $(HOT) --csv $(RESULTS)/results.csv || exit 1; echo; done

sweep: $(R_GPU_BENCH) | $(RESULTS)
	@for b in $(R_GPU_BENCH); do for s in $(SMS); do \
	    ./$$b --n $(N) --reps $(REPS) --hot $(HOT) --sms $$s --csv $(RESULTS)/sm_sweep.csv \
	    || exit 1; echo; done; done

cpu_sweep: $(R_CPU_BENCH) | $(RESULTS)
	@for b in $(R_CPU_BENCH); do for t in $(THREADS); do \
	    ./$$b --n $(N) --reps $(REPS) --hot $(HOT) --threads $$t --csv $(RESULTS)/cpu_sweep.csv \
	    || exit 1; echo; done; done

mixed: $(R_MIX) | $(RESULTS)
	@for b in $(R_MIX); do for m in $(MIXES); do \
	    ./$$b --prefill $(PREFILL) --n $(MIX_N) --reps $(REPS) --mix $$m --csv $(RESULTS)/mixed.csv \
	    || exit 1; done; done

mixed_batch: $(R_MIX) | $(RESULTS)
	@for b in $(R_MIX); do for s in $(BATCHES); do \
	    ./$$b --prefill $(PREFILL) --n $(MIX_N) --reps $(REPS) --mix $(MIX) --batch $$s \
	    --csv $(RESULTS)/mixed.csv || exit 1; done; done

# tables without probe counters (no PROBE_UNIT: cuco, SlabHash) print "skipped"
probes: $(R_PROBE) | $(RESULTS)
	@for b in $(R_PROBE); do \
	    ./$$b --n $(N) --hot $(HOT) --csv $(RESULTS)/probes.csv || exit 1; done

# each figure only if its CSV exists (so plots works after any subset of the runs)
plots: | $(RESULTS)
	@if [ -f $(RESULTS)/results.csv ]; then \
	    $(PYTHON) plot_results.py --csv $(RESULTS)/results.csv --out $(RESULTS)/throughput.png; \
	else echo "no $(RESULTS)/results.csv (make run): skipped"; fi
	@if [ -f $(RESULTS)/sm_sweep.csv ]; then \
	    $(PYTHON) plot_sm_sweep.py --csv $(RESULTS)/sm_sweep.csv --cpu-csv $(RESULTS)/cpu_sweep.csv \
	    --prefix $(RESULTS)/sm_sweep; \
	else echo "no $(RESULTS)/sm_sweep.csv (make sweep): skipped"; fi
	@if [ -f $(RESULTS)/mixed.csv ]; then \
	    $(PYTHON) plot_mixed.py --csv $(RESULTS)/mixed.csv --prefix $(RESULTS)/mixed; \
	else echo "no $(RESULTS)/mixed.csv (make mixed): skipped"; fi
	@if [ -f $(RESULTS)/probes.csv ]; then \
	    $(PYTHON) plot_probes.py --csv $(RESULTS)/probes.csv --results $(RESULTS)/results.csv \
	    --prefix $(RESULTS)/probes; \
	else echo "no $(RESULTS)/probes.csv (make probes): skipped"; fi

# the report's figures (PDF, IEEE column/page widths, no titles) and the per-operation numbers
# as a LaTeX table; report/main.tex includes them from $(FIGS)/. The report has room for a
# subset: three tests of the sweep and six of the mixes (PAPER_TESTS, PAPER_MIXES).
PAPER_TESTS ?= insert,find_hit,insert_hot
PAPER_MIXES ?= 100/0/0,90/10/0,75/25/0,50/50/0,25/75/0,0/100/0
paper_figs:
	@mkdir -p $(FIGS)
	$(PYTHON) plot_results.py --paper --csv $(RESULTS)/results.csv --out $(FIGS)/throughput.pdf \
	    --tex $(FIGS)/throughput_table.tex
	$(PYTHON) plot_sm_sweep.py --paper --csv $(RESULTS)/sm_sweep.csv --cpu-csv $(RESULTS)/cpu_sweep.csv \
	    --prefix $(FIGS)/sm_sweep --ext pdf --tests $(PAPER_TESTS) --only throughput
	$(PYTHON) plot_mixed.py --paper --csv $(RESULTS)/mixed.csv --prefix $(FIGS)/mixed --ext pdf \
	    --mixes $(PAPER_MIXES)
	$(PYTHON) plot_probes.py --paper --csv $(RESULTS)/probes.csv --results $(RESULTS)/results.csv \
	    --prefix $(FIGS)/probes --ext pdf --tex $(FIGS)/probes_table.tex

eval: run probes sweep cpu_sweep mixed mixed_batch
	$(MAKE) --no-print-directory plots

list:
	@echo "built:     $(ALL_BINS)"
	@echo "evaluated: $(R_GPU_BENCH) $(R_CPU_BENCH) $(R_MIX)"
	@echo "probes:    $(R_PROBE)"

clean:
	rm -f $(ALL_BINS) $(ALL_PROBE)

.PHONY: all run sweep cpu_sweep mixed mixed_batch probes plots paper_figs eval list clean
