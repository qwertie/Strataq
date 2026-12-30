// src/common/spec/suffix_drafter.cpp - see include/strata/common/spec/suffix_drafter.hpp.
#include "strata/common/spec/suffix_drafter.hpp"

#include <algorithm>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    while (most_slots_ < capacity_tokens * 2) most_slots_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    reset();
}

void SuffixDrafter::reset() {
    constexpr size_t kFirstSlots = 1u << 12;
    hist_.clear();
    table_.assign(std::min(most_slots_, kFirstSlots), Slot{});
    mask_ = table_.size() - 1;
    used_slots_ = 0;
    last_match_ = 0;
    source_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            ++used_slots_;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (source_ != 0)
            source_ = source_ < hist_.size() && hist_[source_] == tokens[i] ? source_ + 1 : 0;
        hist_.push_back(tokens[i]);
        if (hist_.size() < 3) continue;
        if (used_slots_ * 2 >= table_.size() && table_.size() < most_slots_) {
            table_.assign(table_.size() * 2, Slot{});
            mask_ = table_.size() - 1;
            used_slots_ = 0;
            for (size_t end = 2; end + 1 < hist_.size(); ++end) index(end);
        }
        index(hist_.size() - 1);
    }
}

void SuffixDrafter::index(size_t end) {
    Slot* s = find_slot(key_at(end), true);
    if (s == nullptr) return;
    for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
    s->pos[0] = (uint32_t) end;
    if (s->n < WAYS) ++s->n;
}

int SuffixDrafter::count_match(size_t next) const {
    int len = 0;
    while (len < max_match_ && (size_t) len < next &&
           hist_[next - 1 - (size_t) len] == hist_[hist_.size() - 1 - (size_t) len]) ++len;
    return len;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    size_t best_next = source_;                             // the token after the best match
    int best_len = source_ != 0 ? count_match(source_) : 0;
    if (best_len < min_match_) {
        best_len = 0;
        const Slot* s = find_slot(key_at(cur), false);
        for (int w = 0; s != nullptr && w < s->n; ++w) {
            if (s->pos[w] >= cur) continue;                 // the current suffix itself
            const int len = count_match((size_t) s->pos[w] + 1);
            if (len > best_len) { best_len = len; best_next = (size_t) s->pos[w] + 1; }   // ties keep the newer
        }
    }
    source_ = best_len < min_match_ ? 0 : best_next;
    if (source_ == 0) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_next; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's trigrams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size(), source = source_;
    source_ = 0;
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    source_ = source;
    return k;
}

}  // namespace strata::spec
