// Mixed-operation workload shared by the CPU and GPU mixed benchmarks (plain C++, so the
// .cpp and .cu drivers include the same file and, from the same seed, run identical ops).
//
// A run: pre-fill the table with P keys (untimed), then execute N operations split into
// batches of B. All operations of a batch run concurrently (one kernel launch on the
// GPU; all threads between two barriers on the CPU), in shuffled order, so a warp holds
// a mix of finds, inserts and erases.
//
//   find    hit_pct% of finds target a live key, the rest a key that is never inserted
//   insert  a fresh key (never seen before), so every insert adds a key
//   erase   a live key
//
// Checked by construction: within one batch every key is touched by at most one
// operation, so the outcome does not depend on the interleaving and each op has one
// correct result (exp_res), and after the run the live set is known exactly.
// The value stored for a key is val_of(key), so a hit can be checked without a map.

#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

enum MixOp : int { OP_FIND = 0, OP_INSERT = 1, OP_ERASE = 2 };

struct MixConfig {
    int prefill = 1 << 21;      // keys in the table before timing
    int n       = 1 << 21;      // operations timed (prefill + inserts <= 4M keys)
    int batch   = 1 << 21;      // operations per batch (kernel launch / barrier phase)
    int find_pct = 50, insert_pct = 25, erase_pct = 25;
    int hit_pct  = 50;          // finds that target a live key
    int reps     = 5;
    unsigned seed = 1;
    int threads  = 0;           // CPU only: 0 = all hardware threads
    int sms      = 0;           // GPU only: > 0 limits the GPU to this many SMs
    const char* csv = "mixed.csv";
};

inline MixConfig parse_mix_args(int argc, char** argv, bool cpu) {
    MixConfig c;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : (std::exit(1), argv[0]); };
        if      (a == "--prefill") c.prefill = std::atoi(next());
        else if (a == "--n")       c.n = std::atoi(next());
        else if (a == "--batch")   c.batch = std::atoi(next());
        else if (a == "--mix") {   // find,insert,erase percentages
            if (std::sscanf(next(), "%d,%d,%d", &c.find_pct, &c.insert_pct, &c.erase_pct) != 3) {
                std::fprintf(stderr, "--mix wants F,I,E (percentages)\n");
                std::exit(1);
            }
        }
        else if (a == "--hit")     c.hit_pct = std::atoi(next());
        else if (a == "--reps")    c.reps = std::atoi(next());
        else if (a == "--seed")    c.seed = (unsigned)std::atoi(next());
        else if (a == "--csv")     c.csv = next();
        else if (cpu && a == "--threads") c.threads = std::atoi(next());
        else if (!cpu && a == "--sms")    c.sms = std::atoi(next());
        else {
            std::printf("usage: %s [--prefill P] [--n N] [--batch B] [--mix F,I,E] [--hit PCT] "
                        "[--reps R] [--seed S] [--csv FILE] %s\n",
                        argv[0], cpu ? "[--threads T]" : "[--sms K]");
            std::exit(a == "-h" || a == "--help" ? 0 : 1);
        }
    }
    if (c.find_pct < 0 || c.insert_pct < 0 || c.erase_pct < 0 ||
        c.find_pct + c.insert_pct + c.erase_pct != 100) {
        std::fprintf(stderr, "--mix percentages must be >= 0 and add up to 100\n");
        std::exit(1);
    }
    if (c.batch <= 0 || c.batch > c.n) c.batch = c.n;
    if (c.reps < 1) c.reps = 1;
    return c;
}

// Distinct keys in [0, 2^31) from distinct ids (odd multiplier mod 2^31 is a bijection).
inline int key_of_id(uint32_t id) { return (int)((id * 2654435761u) & 0x7fffffffu); }
inline int val_of(int key) { return (int)((uint32_t)key * 0x9E3779B1u ^ 0x5bd1e995u); }

struct Workload {
    std::vector<int> prefill_keys, prefill_vals;   // inserted before timing
    std::vector<int> op, key, val;                 // N operations, batch after batch
    std::vector<int> exp_res;    // find: 1 found / 0 not; insert: 1 new; erase: 1 erased
    std::vector<int> final_live; // keys that must be present after the run
    std::vector<int> final_dead; // keys that must be absent (erased ones + a sample of misses)
    long n_find = 0, n_insert = 0, n_erase = 0;
};

inline Workload make_workload(const MixConfig& c) {
    Workload w;
    std::mt19937_64 rng(c.seed);
    auto rnd = [&](uint64_t m) { return m ? rng() % m : 0; };

    // id ranges: [0, P) pre-filled, [P, P+N) fresh insert keys, [P+N, P+2N) never inserted
    const uint32_t P = (uint32_t)c.prefill, N = (uint32_t)c.n;
    uint32_t next_fresh = P;

    std::vector<int> live(P);    // current live keys; per batch, [avail, size) are taken
    w.prefill_keys.resize(P);
    w.prefill_vals.resize(P);
    for (uint32_t i = 0; i < P; i++) {
        live[i] = w.prefill_keys[i] = key_of_id(i);
        w.prefill_vals[i] = val_of(live[i]);
    }

    w.op.resize(N); w.key.resize(N); w.val.resize(N); w.exp_res.resize(N);
    std::vector<int> batch_ops;
    std::vector<char> erased_flag;     // parallel to the taken region [avail, size)

    for (uint32_t start = 0; start < N; start += (uint32_t)c.batch) {
        const uint32_t B = std::min<uint32_t>((uint32_t)c.batch, N - start);
        // Type of global op g, by an exact two-level split: op g is a find if the running
        // find quota floor(x * F / 100) steps at g; otherwise it is the j-th non-find op and
        // is an insert if floor(x * I / (I + E)) steps at j. Every prefix of the run, and so
        // every batch, is within one op of the mix (no rounding bias for tiny batches).
        batch_ops.clear();
        for (uint64_t g = start; g < start + B; g++) {
            const uint64_t f = c.find_pct, ie = c.insert_pct + c.erase_pct;
            if ((g + 1) * f / 100 != g * f / 100) { batch_ops.push_back(OP_FIND); continue; }
            const uint64_t j = g - g * f / 100;           // non-find ops before g
            const bool ins = (j + 1) * c.insert_pct / ie != j * c.insert_pct / ie;
            batch_ops.push_back(ins ? OP_INSERT : OP_ERASE);
        }
        std::shuffle(batch_ops.begin(), batch_ops.end(), rng);

        size_t avail = live.size();       // untouched live keys this batch: [0, avail)
        auto take_live = [&](int& k) {    // a live key not yet used in this batch
            if (avail == 0) return false;
            size_t j = rnd(avail);
            std::swap(live[j], live[--avail]);
            k = live[avail];
            return true;
        };
        std::vector<int> new_keys;
        erased_flag.assign(live.size(), 0);

        for (uint32_t i = 0; i < B; i++) {
            const uint32_t g = start + i;
            int o = batch_ops[i], k = 0, res = 0;
            if (o == OP_FIND) {
                if (rnd(100) < (uint64_t)c.hit_pct && take_live(k)) res = 1;
                else k = key_of_id(P + N + (uint32_t)rnd(N));   // never inserted
                w.n_find++;
            } else if (o == OP_INSERT) {
                k = key_of_id(next_fresh++);
                new_keys.push_back(k);
                res = 1;
                w.n_insert++;
            } else {
                if (take_live(k)) { res = 1; erased_flag[avail] = 1; }
                else k = key_of_id(P + N + (uint32_t)rnd(N));   // nothing left: erase a miss
                w.n_erase++;
            }
            w.op[g] = o; w.key[g] = k; w.val[g] = val_of(k); w.exp_res[g] = res;
        }
        // end of batch: drop erased keys, add inserted ones
        size_t keep = avail;
        for (size_t j = avail; j < live.size(); j++) {
            if (erased_flag[j]) w.final_dead.push_back(live[j]);
            else live[keep++] = live[j];
        }
        live.resize(keep);
        live.insert(live.end(), new_keys.begin(), new_keys.end());
    }
    // erased keys may not come back (fresh inserts never reuse a key), so final_dead holds
    for (uint32_t i = 0; i < 1024 && i < N; i++) w.final_dead.push_back(key_of_id(P + N + i));
    w.final_live = std::move(live);
    return w;
}

// Per-op results against the expected ones: res[i] must equal exp_res[i], and a find hit
// must return val_of(key). Prints the first few mismatches.
inline bool check_ops(const Workload& w, const std::vector<int>& res, const std::vector<int>& out) {
    long bad = 0;
    for (size_t i = 0; i < w.op.size(); i++) {
        bool ok = (res[i] != 0) == (w.exp_res[i] != 0);
        if (ok && w.op[i] == OP_FIND && w.exp_res[i]) ok = out[i] == w.val[i];
        if (!ok && bad++ < 5)
            std::fprintf(stderr, "  op %zu (%s key %d): result %d, expected %d\n", i,
                         w.op[i] == OP_FIND ? "find" : w.op[i] == OP_INSERT ? "insert" : "erase",
                         w.key[i], res[i], w.exp_res[i]);
    }
    if (bad) std::fprintf(stderr, "  %ld of %zu ops wrong\n", bad, w.op.size());
    return bad == 0;
}

inline float mix_median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// One CSV row per run; columns shared by the CPU and GPU drivers.
inline void mix_csv_row(const MixConfig& c, const char* device, const char* table, int units,
                        float ms, bool ok) {
    FILE* f = std::fopen(c.csv, "a");
    if (!f) return;
    std::fseek(f, 0, SEEK_END);
    if (std::ftell(f) == 0)
        std::fprintf(f, "device,table,find_pct,insert_pct,erase_pct,hit_pct,prefill,n,batch,"
                        "units,ms,mops,check\n");
    std::fprintf(f, "%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.2f,%s\n", device, table, c.find_pct,
                 c.insert_pct, c.erase_pct, c.hit_pct, c.prefill, c.n, c.batch, units, ms,
                 c.n / ms / 1e3, ok ? "ok" : "FAIL");
    std::fclose(f);
}

inline void mix_print_header(const MixConfig& c, const char* table, const char* device,
                             const char* units) {
    std::printf("table: %s | %s | %s | mix find/ins/erase = %d/%d/%d (hit %d%%) | prefill = %d"
                " | N = %d | batch = %d | reps = %d\n",
                table, device, units, c.find_pct, c.insert_pct, c.erase_pct, c.hit_pct,
                c.prefill, c.n, c.batch, c.reps);
}
