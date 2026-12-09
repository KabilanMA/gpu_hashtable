# Concurrent Hash Tables on Post-Volta GPUs

Two concurrent GPU hash tables, benchmarked against a lock-free CPU hash map and NVIDIA
cuCollections. The write-up is in [report/](report/) (`report/main.pdf`).

| Table | Source | Benchmark name |
|---|---|---|
| Lock-based striped chained table (GPU) | [lock_based/chain_hashtable.cuh](lock_based/chain_hashtable.cuh) | `lock_based` |
| Lock-free (wait-free) linear-probing table (GPU) | [lock_free/open_addressing_thread.cuh](lock_free/open_addressing_thread.cuh) | `open_addr` |
| `cuco::dynamic_map` (GPU baseline) | [third_party/cuCollections](third_party/cuCollections) | `cuco_dynamic` |
| Split-ordered lock-free map (CPU baseline) | [cpu/lfcpu_ht.hpp](cpu/lfcpu_ht.hpp) | `cpu_lockfree` |

## Layout

```
lock_based/, lock_free/, cpu/    the hash tables
bench/bench_common.cuh           GPU per-operation driver (adapter interface, green contexts)
bench/mix_common.cuh             GPU mixed find/insert/erase driver
bench/mix_workload.hpp           mixed workload generator and checker (shared by CPU and GPU)
bench/adapters/*.cuh             one adapter per GPU table
bench/bench_*.cu, bench_*.cpp    per-operation benchmarks  -> ./bench_*
bench/mix_*.cu,   mix_*.cpp      mixed benchmarks          -> ./mix_*
plot_results.py, plot_sm_sweep.py, plot_mixed.py   figures from the CSVs
results/                         CSVs and PNGs of the reported runs
report/                          LaTeX report (figures in report/figures/)
third_party/                     cuCollections and CCCL (git submodules)
```

## 1. Requirements

- An NVIDIA GPU of the Volta generation or newer, and **CUDA 12.4 or newer** with a
  matching driver. The SM sweep uses CUDA green contexts, which need 12.4.
- `g++` with C++17, and GNU `make`.
- Python 3 with `matplotlib`, for the plots.
- `latexmk` and `pdflatex`, only to build the report.

## 2. Getting the code

cuCollections and CCCL are submodules:

```bash
git clone --recursive <repo-url>
# or, in an existing clone:
git submodule update --init --recursive
```

## 3. Building

```bash
make            # build every benchmark in bench/ into the repo root
make list       # show which binaries are built and which are evaluated
make clean      # remove the binaries (keeps results/)
```

Every non-empty `bench/bench_X.cu`, `bench_X.cpp`, `mix_X.cu` or `mix_X.cpp` is built
automatically into `./bench_X` or `./mix_X`:
- `.cu` files are built with `nvcc`, plus the cuCollections include flags and `-lcuda`.
- `.cpp` files are built with `g++ -O3 -march=native -pthread`.

The GPU architecture is read from `nvidia-smi`, falling back to `sm_80`. To override
it, or the compilers:

```bash
make ARCH=89                                  # e.g. L40S; 90 for H100
make NVCC=/usr/local/cuda/bin/nvcc CXX=g++-13
make bench_open_addr                          # a single binary
```

The CPU benchmark needs only `g++`, so `make bench_cpu_lockfree` also works on a
machine without CUDA.

## 4. Running the experiments

```bash
make eval                     # every experiment below, then the plots
make eval PYTHON=/path/to/python    # if matplotlib lives in another interpreter
```

Each experiment can also be run on its own. Results are **appended** to CSVs in
`results/`, and the plots use the latest row of each configuration. To start over,
run `rm -r results`.

| Target | What it runs | Output |
|---|---|---|
| `make run` | per-operation throughput: `insert`, `find_hit`, `find_miss`, `erase`, `insert_hot` | `results.csv` |
| `make sweep` | every GPU table on `SMS` SMs (green contexts) | `sm_sweep.csv` |
| `make cpu_sweep` | the CPU table on `THREADS` threads | `cpu_sweep.csv` |
| `make mixed` | concurrent find/insert/erase mixes (`MIXES`), one batch | `mixed.csv` |
| `make mixed_batch` | one mix (`MIX`) over batch sizes (`BATCHES`) | `mixed.csv` |
| `make plots` | screen figures (PNG) from whichever CSVs exist | `results/*.png` |
| `make paper_figs` | report figures (PDF) and results table | `report/figures/` |

Only the tables in `REPORT` are run (default: `lock_based open_addr cuco_dynamic
cpu_lockfree`); use `REPORT=all` to include every built benchmark. Other parameters can be
overridden on the command line:

| Variable | Default | Meaning |
|---|---|---|
| `N` | 4194304 (2^22) | operations per test |
| `REPS` | 5 | repetitions (median is reported) |
| `HOT` | 1024 | distinct keys in the `insert_hot` contention test |
| `SMS` | `2 4 8 16 32 64 96 128 142` | SM counts for the GPU sweep |
| `THREADS` | `1 2 4 8 16 32 48 64` | thread counts for the CPU sweep |
| `PREFILL` | 4194304 | keys inserted (untimed) before a mixed run |
| `MIXES` | `100,0,0 90,10,0 ... 0,100,0` | find,insert,erase percentages for `make mixed` (no erase by default) |
| `MIX` | `50,50,0` | the mix used by `make mixed_batch` |
| `BATCHES` | `1024 ... 4194304` | batch sizes for `make mixed_batch` |

### 4.1 Throughput of each operation → `results.csv`

```bash
make run
python3 plot_results.py                 # -> throughput.png
python3 plot_results.py --out fig.pdf --linear
```

Each table runs five tests of `N` operations each:

- `insert`: distinct keys into an empty table
- `find_hit`: lookups of keys that are present
- `find_miss`: lookups of keys that are absent
- `erase`: removal of keys that are present
- `insert_hot`: `N` inserts over only `HOT` distinct keys, to create contention

The GPU tables use the whole GPU and the CPU table uses all hardware threads.

### 4.2 Scalability → `sm_sweep.csv`, `cpu_sweep.csv`

```bash
make sweep          # every GPU table on 2, 4, ... SMs (via green contexts)
make cpu_sweep      # the CPU table on 1, 2, ... threads
python3 plot_sm_sweep.py                # -> sm_sweep_throughput.png, sm_sweep_efficiency.png
python3 plot_sm_sweep.py --cpu-csv none # GPU only
```

The default `SMS` list goes up to 142 SMs. Set it to your GPU's SM count, and set
`THREADS` to your CPU's thread count:

```bash
make sweep SMS="2 4 8 16 32 64 108"     # e.g. A100 (108 SMs)
make cpu_sweep THREADS="1 2 4 8 16"
```

The green context rounds the SM count up to the hardware's granularity.

### 4.3 Mixed find / insert workloads → `mixed.csv`

```bash
make mixed          # each op mix in MIXES, one batch of N ops
make mixed_batch    # one mix (MIX) over the batch sizes in BATCHES
python3 plot_mixed.py                   # -> mixed_mix.png, mixed_batch.png
python3 plot_mixed.py --prefix fig/mixed --ext pdf
```

A mixed run works like this:

1. The table is pre-filled with `PREFILL` keys. This part is not timed.
2. `N` shuffled operations run in batches. A batch is one kernel launch on the GPU, or
   one barrier phase on the CPU.
3. Each result is checked. Rows whose check fails are skipped by the plot script, which
   prints a warning.
| `N` | 4194304 (2^22) | operations per test (`run`, `sweep`, `cpu_sweep`) |
| `REPS` | 5 | timed repetitions; the median is reported |
| `HOT` | 1024 | distinct keys in `insert_hot` |
| `SMS` | `2 4 8 16 32 64 96 128 142` | SM counts; set to your GPU's (142 = L40S) |
| `THREADS` | `1 2 4 8 16 32 48 64` | CPU thread counts; set to your CPU's |
| `PREFILL`, `MIX_N` | 2097152 (2^21) | keys pre-filled and operations timed in mixed runs |
| `MIXES` | `100,0,0 90,10,0 ... 0,50,50` | find,insert,erase percentages for `make mixed` |
| `MIX` | `50,25,25` | the mix used by `make mixed_batch` |
| `BATCHES` | `1024 ... 2097152` | batch sizes for `make mixed_batch` |
| `PAPER_TESTS`, `PAPER_MIXES` | see Makefile | subsets drawn in the report's figures |

Examples:

```bash
make run REPORT=all N=16777216 REPS=10
make sweep SMS="2 8 32 108"                 # e.g. A100 (108 SMs)
make mixed MIXES="90,5,5 50,25,25" PREFILL=1048576
```

How the experiments work:

- **Per-operation tests** (`bench_common.cuh`): each test runs `N` operations on a table
  sized so it never grows, and checks every result.
- **Mixed runs** (`mix_workload.hpp`, `mix_common.cuh`):
  - Each batch is one kernel. Each thread dispatches on its own operation.
  - cuCollections cannot mix operations in one kernel, so it runs each batch as three
    kernels: find, insert, erase.
  - No key is touched twice in a batch. Every operation therefore has one correct
    result, and the final contents of the table are checked.
  - A failed run is marked `FAIL` in the CSV and skipped by the plots.

> **Note:** the mixed drivers `bench/mix_lock_based.cu`, `bench/mix_open_addr.cu`,
> `bench/mix_cuco_dynamic.cu` and `bench/mix_cpu_lockfree.cpp` are not in the tree at the
> moment, so `make mixed` and `make mixed_batch` build nothing. A GPU driver is two lines:
> include its adapter and `mix_common.cuh`, then call `run_mixed<Adapter>(argc, argv)` from `main`.

### Running a binary directly

```bash
./bench_lock_based   [--n N] [--reps R] [--hot H] [--sms K] [--csv FILE]
./bench_cpu_lockfree [--n N] [--reps R] [--hot H] [--threads T] [--csv FILE]
./mix_<table>        [--prefill P] [--n N] [--batch B] [--mix F,I,E] [--hit PCT]
                     [--reps R] [--seed S] [--csv FILE] [--sms K | --threads T]
```

`--help` prints the options. If `--csv` is not given, the output goes to:
- `results.csv` by default;
- `sm_sweep.csv` with `--sms`;
- `cpu_sweep.csv` with `--threads`;
- `mixed.csv` for the `mix_*` binaries.

## 5. Plots and the report

```bash
make plots                       # results/throughput.png, sm_sweep_*.png, mixed_*.png
make paper_figs                  # report/figures/*.pdf and throughput_table.tex
cd report && latexmk -pdf main.tex
```

The plot scripts can also be run by hand. `--help` lists their options:
- `--paper`: PDF output sized for the report.
- `--tests`, `--mixes`: plot only some of the tests or mixes.
- `--tex`: write the results as a LaTeX table.

## 6. Adding a table

1. Write an adapter in `bench/adapters/`. It needs `create`, `destroy`, `insert`, `find`
   and `erase`; the interface is at the top of `bench/bench_common.cuh`. Optionally, add
   `mixed` and `size` to run mixed batches as one kernel (see `bench/mix_common.cuh`).
2. Add `bench/bench_<name>.cu`, which includes the adapter and calls `run_benchmark`.
   Optionally, add `bench/mix_<name>.cu`.
3. Run `make`, then evaluate with `REPORT="... <name>"` or `REPORT=all`. To give the table
   a fixed colour and label in the plots, add it to `TABLES` in `plot_results.py`.
