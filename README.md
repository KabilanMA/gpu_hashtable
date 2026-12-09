# GPU Concurrent Hash Tables

Concurrent hash tables on the GPU, compared against NVIDIA cuCollections and a CPU
lock-free baseline:

| Table | Source | Benchmark binaries |
|---|---|---|
| Lock-based chained hash table (GPU) | [lock_based/chain_hashtable.cuh](lock_based/chain_hashtable.cuh) | `bench_lock_based`, `mix_lock_based` |
| Warp-cooperative lock-free chained table (GPU) | [lock_free/lchain_ht.hpp](lock_free/lchain_ht.hpp) | `bench_lockfree` |
| Split-ordered lock-free hash map (CPU, Shalev & Shavit) | [cpu/lfcpu_ht.hpp](cpu/lfcpu_ht.hpp) | `bench_cpu_lockfree`, `mix_cpu_lockfree` |
| cuCollections `static_map` / `dynamic_map` (GPU baselines) | [third_party/cuCollections](third_party/cuCollections) | `bench_cuco`, `bench_cuco_dynamic` |

## 1. Requirements

- **NVIDIA GPU** and **CUDA Toolkit 12.4 or newer**, with a driver that supports it. The
  `--sms` option uses CUDA green contexts, which need 12.4+.
- **g++** with C++17 support, for the CPU table.
- **GNU make**.
- **Python 3 with matplotlib**, for the plots: `pip install matplotlib`.
- **A LaTeX distribution** (`latexmk`, `pdflatex`, `bibtex`), only if you want to build the report.

## 2. Getting the code

cuCollections and CCCL are git submodules. Clone with:

```bash
git clone --recursive <repo-url>
# or, in an existing clone:
git submodule update --init --recursive
```

## 3. Building

From the repository root:

```bash
make            # builds every benchmark into the repo root
make clean      # removes the binaries (keeps any .csv results)
```

`make` builds:

- `bench/bench_*.cu` → `./bench_*` (GPU, with `nvcc`)
- `bench/bench_*.cpp` → `./bench_*` (CPU, with `g++ -O3 -march=native -pthread`)
- `bench/mix_*.{cu,cpp}` → `./mix_*` (mixed-operation benchmarks)

The GPU architecture is read from `nvidia-smi`. If that fails, it defaults to `sm_80`.
You can override it, or the compilers:

```bash
make ARCH=90                 # e.g. H100
make NVCC=/usr/local/cuda/bin/nvcc CXX=g++-13
```

To build a single binary, run e.g. `make bench_lock_based` or `make bench_cpu_lockfree`.
The CPU benchmarks need only `g++`, so they also build on a machine without CUDA.

## 4. Running the experiments

Every benchmark **appends** to a CSV in the repo root and writes a header if the file
is new. Delete the old CSVs before a fresh set of runs, so results from different
machines or settings don't mix:

```bash
rm -f results.csv sm_sweep.csv cpu_sweep.csv mixed.csv
```

Every reported time is the median of `REPS` runs. You can override the size parameters
on any target, e.g. `make run N=16777216 REPS=10`.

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

Examples:

```bash
make mixed MIXES="90,10,0 50,50,0" PREFILL=1048576
make mixed_batch MIX=90,10,0
```

### 4.4 Running a binary directly

Every binary prints its options with `--help`:

```bash
./bench_lock_based   [--n N] [--reps R] [--hot H] [--sms K] [--csv FILE]
./bench_cpu_lockfree [--n N] [--reps R] [--hot H] [--threads T] [--csv FILE]
./mix_lock_based     [--prefill P] [--n N] [--batch B] [--mix F,I,E] [--hit PCT] \
                     [--reps R] [--seed S] [--csv FILE] [--sms K]
./mix_cpu_lockfree   ... same as above, with [--threads T] instead of [--sms K]
```

Output files:

- Passing `--sms` sends results to `sm_sweep.csv`.
- Passing `--threads` to `bench_cpu_lockfree` sends results to `cpu_sweep.csv`.
- Otherwise the `bench_*` binaries write to `results.csv` and the `mix_*` binaries to `mixed.csv`.
- `--csv FILE` overrides all of these.

## 5. Building the report

```bash
cd report
latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## 6. Adding a new table

1. Write an adapter struct as described at the top of
   [bench/bench_common.cuh](bench/bench_common.cuh). It needs `name`, `create`, `destroy`,
   `insert`, `find` and `erase`.
2. Put it in a new file `bench/bench_<name>.cu`.

`make` picks the file up automatically, and the new table appears in every experiment
above.
