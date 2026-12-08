// Lock-free CPU hash map: the split-ordered list of "The Art of Multiprocessor
// Programming", Section 13.3 (LockFreeHashSet, after Shalev and Shavit, "Split-Ordered
// Lists: Lock-Free Extensible Hash Tables", JACM 2006).
//
// The idea (book 13.3.1-13.3.3)
//   * All entries live in ONE lock-free sorted linked list (the book's LockFreeList of
//     Section 9.8: Harris-Michael list, logical deletion by marking a node's next
//     pointer, physical removal by whoever finds the marked node).
//   * The list is sorted by the bit-reversed hash ("split order"). Then the keys of
//     bucket b, for any power-of-two bucket count, form one contiguous run of the list,
//     and doubling the bucket count splits every run in two without moving any node.
//   * Each bucket is a pointer to a sentinel node at the start of its run. Buckets are
//     initialized lazily: the first operation that touches bucket b inserts its
//     sentinel after the sentinel of its parent bucket (b with its top bit cleared).
//   * Resizing is one CAS that doubles bucket_size; no entry ever moves.
//
// Split-order keys (64 bits, so every 32-bit hash fits):
//     regular node for hash h:   (reverse32(h) << 1) | 1     (lowest bit 1)
//     sentinel of bucket b:      (reverse32(b) << 1)         (lowest bit 0)
// so a bucket's sentinel sorts just before all keys of that bucket. hash_int is a
// bijection on 32-bit integers, so distinct keys have distinct split-order keys.
//
// Differences from the book, and why
//   * Map, not set: insert of a present key overwrites its value (atomic store).
//   * The bucket array grows: the book uses a fixed-capacity array "for simplicity".
//     Here it is a table of lazily allocated segments, segment s holding buckets
//     [2^(s-1), 2^s), so it can grow to 2^31 buckets with no copying.
//   * Size counter: the book uses one AtomicInteger. With 64 threads that single cache
//     line serializes every insert and erase, so the count is split over padded shards
//     and the resize policy is checked once per 1024 increments of a shard.
//   * Memory reclamation: Java has a garbage collector. Here nodes come from per-thread
//     chunks owned by the table and are freed only when the table is destroyed, so a
//     thread can never touch freed memory and node addresses are never reused (no ABA).
//     Erased nodes are therefore not reused while the table lives.

#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lfcpu {

class SplitOrderedMap {
public:
    // initial_buckets: power of two (the book starts with 2).
    // threshold: average entries per bucket before bucket_size doubles (book: 4).
    explicit SplitOrderedMap(uint32_t initial_buckets = 2, int threshold = 4)
        : bucket_size_(round_pow2(initial_buckets)), threshold_(threshold), id_(next_id_++) {
        for (auto& s : segs_) s.store(nullptr, std::memory_order_relaxed);
        for (auto& c : shards_) c.v.store(0, std::memory_order_relaxed);
        Node* head = alloc();                              // sentinel of bucket 0
        head->so = 0;
        head->key = 0;
        head->next.store(0, std::memory_order_relaxed);
        bucket_slot(0).store(head, std::memory_order_release);
    }

    ~SplitOrderedMap() {
        for (auto& s : segs_) delete[] s.load(std::memory_order_relaxed);
        Chunk* c = chunks_.load(std::memory_order_relaxed);
        while (c) { Chunk* n = c->next; delete c; c = n; }
    }

    SplitOrderedMap(const SplitOrderedMap&) = delete;
    SplitOrderedMap& operator=(const SplitOrderedMap&) = delete;

    // Upsert. Returns true if the key was new.
    bool insert(int key, int val) {
        uint32_t h = hash_int((uint32_t)key);
        Node* head = bucket_sentinel(h & (bucket_size_.load(std::memory_order_acquire) - 1));
        Node* node = alloc();
        node->so = regular_key(h);
        node->key = key;
        node->val.store(val, std::memory_order_relaxed);
        Node* got = list_insert(head, node);
        if (got != node) {                                 // present: overwrite the value
            got->val.store(val, std::memory_order_relaxed);
            unalloc(node);
            return false;
        }
        count(+1);
        return true;
    }

    bool find(int key, int* out) {
        uint32_t h = hash_int((uint32_t)key);
        Node* head = bucket_sentinel(h & (bucket_size_.load(std::memory_order_acquire) - 1));
        Node *pred, *curr;
        if (!list_find(head, regular_key(h), pred, curr)) return false;
        *out = curr->val.load(std::memory_order_relaxed);
        return true;
    }

    bool erase(int key) {
        uint32_t h = hash_int((uint32_t)key);
        Node* head = bucket_sentinel(h & (bucket_size_.load(std::memory_order_acquire) - 1));
        if (!list_remove(head, regular_key(h))) return false;
        count(-1);
        return true;
    }

    long size() const {
        long s = 0;
        for (auto& c : shards_) 
            s += c.v.load(std::memory_order_relaxed);
        return s;
    }

    uint32_t bucket_count() const { return bucket_size_.load(std::memory_order_relaxed); }

private:
    // nodes
    struct Node {
        uint64_t so;                        // split-order key
        int key;
        std::atomic<int> val;
        std::atomic<uintptr_t> next;        // Node* | mark bit (bit 0)
    };
    static Node* ptr(uintptr_t x) { return reinterpret_cast<Node*>(x & ~uintptr_t(1)); }
    static bool marked(uintptr_t x) { return x & 1; }
    static uintptr_t raw(Node* n) { return reinterpret_cast<uintptr_t>(n); }

    // hashing / split order
    static uint32_t hash_int(uint32_t x) {  // bijective 32-bit mixer (same as the GPU tables)
        x ^= x >> 16; x *= 0x7feb352du;
        x ^= x >> 15; x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }
    static uint32_t reverse32(uint32_t x) {
        x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
        x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
        x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
        x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
        return (x >> 16) | (x << 16);
    }
    static uint64_t regular_key(uint32_t h) { return ((uint64_t)reverse32(h) << 1) | 1; }
    static uint64_t sentinel_key(uint32_t b) { return (uint64_t)reverse32(b) << 1; }
    static uint32_t round_pow2(uint32_t n) { uint32_t p = 1; while (p < n) p <<= 1; return p; }

    // lock-free list (book 9.8)
    // Window search: on return pred->so < so <= curr->so (or curr == null), and both were
    // unmarked when read. Marked nodes met on the way are unlinked (book: "snip").
    bool list_find(Node* head, uint64_t so, Node*& pred, Node*& curr) {
    retry:
        pred = head;
        curr = ptr(pred->next.load(std::memory_order_acquire));
        while (true) {
            if (!curr) return false;
            uintptr_t succ = curr->next.load(std::memory_order_acquire);
            while (marked(succ)) {                         // curr is logically deleted
                uintptr_t expect = raw(curr);
                if (!pred->next.compare_exchange_strong(expect, raw(ptr(succ)),
                                                        std::memory_order_acq_rel,
                                                        std::memory_order_acquire))
                    goto retry;                            // pred changed: start over
                curr = ptr(succ);
                if (!curr) return false;
                succ = curr->next.load(std::memory_order_acquire);
            }
            if (curr->so >= so) return curr->so == so;
            pred = curr;
            curr = ptr(succ);
        }
    }

    // Insert node in order. Returns node, or the node already holding its key.
    Node* list_insert(Node* head, Node* node) {
        Node *pred, *curr;
        while (true) {
            if (list_find(head, node->so, pred, curr)) return curr;
            node->next.store(raw(curr), std::memory_order_relaxed);
            uintptr_t expect = raw(curr);
            if (pred->next.compare_exchange_strong(expect, raw(node),
                                                   std::memory_order_release,  // publish node
                                                   std::memory_order_relaxed))
                return node;
        }
    }

    // Logical removal (mark curr->next), then one attempt at physical removal.
    bool list_remove(Node* head, uint64_t so) {
        Node *pred, *curr;
        while (true) {
            if (!list_find(head, so, pred, curr)) return false;
            uintptr_t succ = curr->next.load(std::memory_order_acquire);
            if (marked(succ)) continue;                    // someone else is removing it
            if (!curr->next.compare_exchange_strong(succ, succ | 1,
                                                    std::memory_order_acq_rel,
                                                    std::memory_order_relaxed))
                continue;                                  // next changed: retry
            uintptr_t expect = raw(curr);                  // snip; list_find does it otherwise
            pred->next.compare_exchange_strong(expect, succ, std::memory_order_acq_rel,
                                               std::memory_order_relaxed);
            return true;
        }
    }

    // buckets (book 13.3.3)
    static constexpr int MAX_SEG = 33;                     // buckets up to 2^32
    std::atomic<std::atomic<Node*>*> segs_[MAX_SEG];

    std::atomic<Node*>& bucket_slot(uint32_t b) {
        int s = b == 0 ? 0 : 32 - __builtin_clz(b);        // segment of bucket b
        uint32_t base = s == 0 ? 0 : (1u << (s - 1));
        uint32_t len = s == 0 ? 1 : (1u << (s - 1));
        std::atomic<Node*>* seg = segs_[s].load(std::memory_order_acquire);
        if (!seg) {                                        // allocate on first use
            auto* fresh = new std::atomic<Node*>[len]();   // all null
            if (segs_[s].compare_exchange_strong(seg, fresh, std::memory_order_acq_rel,
                                                 std::memory_order_acquire))
                seg = fresh;
            else
                delete[] fresh;                            // another thread won
        }
        return seg[b - base];
    }

    // Book: getParent clears the most significant set bit of b.
    static uint32_t parent_of(uint32_t b) { return b & ~(0x80000000u >> __builtin_clz(b)); }

    Node* bucket_sentinel(uint32_t b) {
        std::atomic<Node*>& slot = bucket_slot(b);
        Node* s = slot.load(std::memory_order_acquire);
        if (s) return s;
        return initialize_bucket(b, slot);
    }

    // Book: initializeBucket. Insert b's sentinel into the list, starting the search at
    // the parent's sentinel (initialized first, recursively). If another thread already
    // inserted it, list_insert returns that node and ours is given back.
    Node* initialize_bucket(uint32_t b, std::atomic<Node*>& slot) {
        Node* parent = bucket_sentinel(parent_of(b));
        Node* node = alloc();
        node->so = sentinel_key(b);
        node->key = 0;
        Node* s = list_insert(parent, node);
        if (s != node) unalloc(node);
        slot.store(s, std::memory_order_release);
        return s;
    }

    // size and resize policy
    static constexpr int SHARDS = 64;
    struct alignas(64) Shard { std::atomic<long> v; };
    Shard shards_[SHARDS];
    std::atomic<uint32_t> bucket_size_;
    const int threshold_;

    void count(int d) {
        static std::atomic<int> next_shard{0};
        thread_local int shard = next_shard++ % SHARDS;
        long c = shards_[shard].v.fetch_add(d, std::memory_order_relaxed) + d;
        if (d > 0 && (c & 1023) == 0) maybe_resize();
    }

    // Book: if (setSize / bucketSize > THRESHOLD) bucketSize.compareAndSet(b, 2 * b)
    void maybe_resize() {
        uint32_t b = bucket_size_.load(std::memory_order_relaxed);
        if (b < (1u << 31) && size() / (long)b > threshold_)
            bucket_size_.compare_exchange_strong(b, 2 * b, std::memory_order_acq_rel);
    }

    // node allocation
    static constexpr int CHUNK = 4096;
    struct Chunk { Chunk* next; Node nodes[CHUNK]; };
    std::atomic<Chunk*> chunks_{nullptr};
    const uint64_t id_;
    static inline std::atomic<uint64_t> next_id_{1};

    struct Local { uint64_t owner = 0; Node* cur = nullptr; Node* end = nullptr; };
    static Local& local() { thread_local Local l; return l; }

    Node* alloc() {
        Local& l = local();
        if (l.owner != id_ || l.cur == l.end) {            // new chunk for this thread
            Chunk* c = new Chunk;
            c->next = chunks_.load(std::memory_order_relaxed);
            while (!chunks_.compare_exchange_weak(c->next, c, std::memory_order_release,
                                                  std::memory_order_relaxed)) {}
            l.owner = id_;
            l.cur = c->nodes;
            l.end = c->nodes + CHUNK;
        }
        return l.cur++;
    }

    // Give back the node just allocated (it was never published).
    void unalloc(Node* n) {
        Local& l = local();
        if (l.owner == id_ && l.cur == n + 1) l.cur = n;
    }
};

}
