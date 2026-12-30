// include/strata/common/state/restore_points.hpp - restore points: which one a new prompt goes back to, which of the
// ones a request asks for its read keeps, and which one gives way to a new one.  A restore point is the state at a
// position that cutting the rest of the state back cannot give (DeepSeek V4.1's window rings and compressor partial
// groups, Qwen3.8's recurrent state; the rest of the state is indexed by position).  Besides the points a model keeps
// on its own (DeepSeek: the end of its last prompt, the position before it, the anchor; Qwen3.8: its checkpoint
// chain), the server may ask for more on a request line (marks=<pos>,..., tail=<pos> and shared=<pos>): the start of
// the last user message, a point near the prompt's tail, the end of a start that other conversations share (a system
// prompt and its tools).  The read stops at each to keep it, or the model copies it on the way, so a prompt that
// differs from the conversation after one of them - its last message edited, a new question after the same document, a
// history rendered again - goes back there instead of further.  From Project Maya's ds4_marks.hpp (upstream
// src/dsv41/ds4_marks.hpp); strata-dsv41's serve loop and the paged engine (src/common/serve/paged_engine.cpp) plan
// with it.  No GPU dependencies (restore_points_test.cpp).
#pragma once

#include "strata/base/settings.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace strata::core {

// the restore points a conversation keeps besides its own, at most (MAYA_DS4_RESTORE_POINTS is clamped to it)
constexpr int kMarksMax = 16;

/// mark_plan's `gap`: a restore point closer than this to where the read starts, or to the one before it, is kept there
/// (a read of a few tokens alone costs more than reading them again)
constexpr int64_t kMarkGap = 16;

/// The host memory one prompt's read may give to the restore points its request asked for: room for the three a chat's
/// prompt asks for (the shared start, the last user message's start, the tail) at Qwen3.8's 117,683,200 bytes each
/// (its recurrent state, as the memory report gives it), half the six checkpoints strata-qwen4 keeps a conversation
/// (--prompt-cache); a DeepSeek V4.1 point (~3 MB) is far below it, so DeepSeek keeps its own cap
/// (STRATA_DS4_RESTORE_POINTS).
constexpr uint64_t kRestorePointBytes = 384ull << 20;

/// Gets mark_plan's `cap` for points of `point_bytes` each: as many as kRestorePointBytes holds, at most `most` (the
/// model's own cap).
inline int get_restore_point_cap(uint64_t point_bytes, int most) {
    const uint64_t fit = point_bytes ? kRestorePointBytes / point_bytes : UINT64_MAX;
    return (int) std::min<uint64_t>(fit, (uint64_t) std::max(most, 0));
}

// the latest of the points `at` (positions; -1: none) at or before `limit` - where the state's tokens still agree with
// the new prompt - and at or before the state's own position `pos`; the first of equal ones; -1: none
inline int latest_point(const std::vector<int64_t>& at, int64_t limit, int64_t pos) {
    int b = -1;
    for (size_t i = 0; i < at.size(); ++i)
        if (at[i] >= 0 && at[i] <= limit && at[i] <= pos && (b < 0 || at[i] > at[(size_t) b])) b = (int) i;
    return b;
}

// a restore point a prompt's read keeps: where, and whether it is the shared start (kept before the others)
struct MarkAt {
    int64_t pos = 0;
    bool shared = false;
    /// false: only one of the model's own checkpoints (prompt_checkpoint.hpp), which does not restart the paged
    /// engine's read chunks
    bool asked = true;
};

// The restore points the read of a prompt's tokens [from, total) keeps, in order, from the positions a request asks
// for (`asked`, and `shared`: -1 none): those the read starts at or goes past - from `from` (the state there, kept
// before the read) to short of the prompt's last token (checkpoint 1 keeps the state before it).  One inside a
// picture's span (`spans`: start, length) is moved to the span's start (a span is read whole); one fewer than `gap`
// tokens past `from` is kept at `from` (no read of its own for a few tokens), and of two fewer than `gap` apart the
// first is kept, with the second's role too.  At most `cap`: the shared start first, then the latest.
inline std::vector<MarkAt> mark_plan(const std::vector<int64_t>& asked, int64_t shared, int64_t from, int64_t total,
                                     int cap, int64_t gap,
                                     const std::vector<std::pair<int64_t, int64_t>>& spans = {}) {
    std::vector<MarkAt> v;
    if (cap <= 0 || from < 0 || total - from < 2) return v;
    const auto add = [&](int64_t p, bool sh) {
        for (const auto& s : spans)
            if (p > s.first && p < s.first + s.second) p = s.first;
        if (p < from || p >= total - 1) return;
        if (p - from < gap) p = from;
        v.push_back({p, sh});
    };
    for (int64_t p : asked) add(p, false);
    if (shared >= 0) add(shared, true);
    std::stable_sort(v.begin(), v.end(), [](const MarkAt& a, const MarkAt& b) { return a.pos < b.pos; });
    std::vector<MarkAt> out;
    for (const MarkAt& m : v) {
        if (!out.empty() && m.pos - out.back().pos < std::max<int64_t>(gap, 1)) {
            out.back().shared = out.back().shared || m.shared;
            continue;
        }
        out.push_back(m);
    }
    while ((int) out.size() > cap) {   // (the earliest that is not the shared start goes first)
        auto it = std::find_if(out.begin(), out.end(), [](const MarkAt& m) { return !m.shared; });
        out.erase(it == out.end() ? out.begin() : it);
    }
    return out;
}

// The tail point's cost on this PC, as strata-dsv41's serve loop weighs it (the server's tail=<pos>,
// MAYA_DS4_RESTORE_TAIL; #668).  The read stops there, so
// the tokens after it are a run of their own: where most experts are not in VRAM, that short run costs nearly a whole
// pass over them (each expert's weights read for a few rows - on the CPU lane, or lent to the GPU's prompt path one
// run at a time; on a layer split whose experts stream, one more pass of them through every stage, one stage after
// another), seconds on a long prompt that a single run did not spend.  Measured on the reads that kept the point, in
// wall time a token: the run after it against the runs before it.  Read as one run, the tail's tokens would have cost
// about the long read's time a token (the long-prompt skip's cut moves with the run's end, and a split's pipeline fills
// and drains once either way), so the point costs what its run spends beyond that.  It is kept while that is no more
// than reading its tokens again: a ratio of 2 or less.  (v1.1.39 compared the time a routed expert pick took, over the
// split's stages: a run's fixed cost - the experts streamed again, the stages one after another - hid behind both, and
// a 4-GPU split kept a point that cost 4-9x, #668.)  Until two reads have measured it the point is kept, and one tail
// point in `probe` is kept while it is left out, to measure again (the cost moves with the experts the PC holds in
// VRAM).  The serve helpers also report policy decisions (restore_points_test.cpp).
struct TailCost {
    int n = 0;              // the reads measured
    double ratio = 0.0;     // their tail run's time a token over the rest of the read's, a running mean (the last two
                            // halves: the first read after a start is slow everywhere)
    int left_out = 0;       // tail points left out since the last one kept
    double last_tail_ms = 0.0, last_main_ms_token = 0.0;   // the last read measured (the log's line)
    size_t last_tail_tokens = 0;
    static constexpr double kKeepAt = 2.0;
    // a read that kept the point: its runs before it (ms, tokens) and its run after it (ms, tokens).  A read too short
    // before the point to be a long run's rate (`tail_tokens` x 4 tokens or fewer) is not counted: false
    bool add(double ms_main, size_t main_tokens, double ms_tail, size_t tail_tokens) {
        if (!(ms_main > 0.0) || !(ms_tail > 0.0) || tail_tokens == 0 || main_tokens <= 4 * tail_tokens) return false;
        const double r = (ms_tail / (double) tail_tokens) / (ms_main / (double) main_tokens);
        last_tail_ms = ms_tail;
        last_tail_tokens = tail_tokens;
        last_main_ms_token = ms_main / (double) main_tokens;
        ratio = n == 0 ? r : 0.5 * (ratio + r);
        ++n;
        left_out = 0;
        return true;
    }
    bool measured() const { return n >= 2; }
    bool costly() const { return measured() && ratio > kKeepAt; }
    // keep the next tail point?  (a point left out counts towards the next probe)
    bool keep(int probe = 32) {
        if (!costly()) return true;
        if (++left_out >= probe) {
            left_out = 0;
            return true;
        }
        return false;
    }

    /// Decides whether a serve loop stops at the requested tail and reports suppression after `who` on stderr.
    /// STRATA_DS4_RESTORE_TAIL_AUTO=0 keeps it always.
    bool keep_tail(const char* who) {
        if (!is_weighed())
            return true;
        const bool was = costly(), kept = keep();
        if (was && !said_off) {
            std::fprintf(stderr, "%s: the tail restore point is left out on this PC: its read stop cost %.1fx a long "
                                 "read's time a token (more than reading its tokens again: the last tail run %zu "
                                 "tokens in %.0f ms, the long read %.2f ms a token); one in 32 still keeps it, to "
                                 "measure again (STRATA_DS4_RESTORE_TAIL_AUTO=0 keeps it always)\n",
                         who, ratio, last_tail_tokens, last_tail_ms, last_main_ms_token);
            said_off = true;
        }
        return kept;
    }
    /// Records a completed read's runs before and after its tail, reporting when the point becomes cheap enough.
    void measure_tail(const char* who, double ms_main, size_t main_tokens, double ms_tail, size_t tail_tokens) {
        if (!is_weighed())
            return;
        const bool was = costly(), known = measured();
        if (add(ms_main, main_tokens, ms_tail, tail_tokens) &&
            ((was && !costly()) || (!known && measured() && !costly())))
            std::fprintf(stderr, "%s: the tail restore point is kept%s: its read stop costs %.1fx a long read's time a "
                                 "token (2x or less: no more than reading its tokens again; the last tail run %zu "
                                 "tokens in %.0f ms, the long read %.2f ms a token)\n",
                         who, was ? " again" : "", ratio, last_tail_tokens, last_tail_ms, last_main_ms_token);
    }

private:
    bool said_off = false;   // (keep_tail) the point's leaving out was said
    // STRATA_DS4_RESTORE_TAIL_AUTO (1): the tail point is left out where its cost is measured higher than reading its
    // tokens again; 0: kept on every read that reaches it
    static bool is_weighed() {
        static const bool on = strata::settings().is_on("ds4-restore-tail-auto", true);
        return on;
    }
};

// a kept restore point as the choice of the one to give up sees it
struct MarkUse {
    int64_t pos = 0;
    bool shared = false;
    uint64_t used = 0;   // (its last use: kept or gone back to - a clock that only grows)
};

// the restore point that gives way to a new one when a conversation holds its cap: the least recently used of those
// that are not a shared start, else the least recently used; -1: none held.  With the new one in `v` too (last, the
// most recently used), an ordinary one is refused (its index picked) where every point held is a shared start, so the
// shared start is kept longest even under a cap of one
inline int mark_victim(const std::vector<MarkUse>& v) {
    for (int pass = 0; pass < 2; ++pass) {
        int b = -1;
        for (size_t i = 0; i < v.size(); ++i)
            if ((pass == 1 || !v[i].shared) && (b < 0 || v[i].used < v[(size_t) b].used)) b = (int) i;
        if (b >= 0) return b;
    }
    return -1;
}

/// Gets the point at position `at` of a conversation's restore points, marked used (gone back to, or kept again), or
/// nullptr.  `clock`, the chain's use clock, first moves past every point's use: a chain back from a pause keeps its
/// own.  `Point` has `pos`, `used` and `shared`.
template <class Point>
Point* touch_restore_point(std::vector<Point>& points, uint64_t& clock, int64_t at) {
    Point* there = nullptr;
    for (Point& x : points) {
        clock = std::max(clock, x.used);
        if (x.pos == at)
            there = &x;
    }
    if (there != nullptr)
        there->used = ++clock;
    return there;
}

/// Gets the restore point to capture the state at position `at` into, making room under `cap` by `pick` (mark_victim's
/// signature, the new point last): the one that gives way moves last with its payload buffers, for the caller to
/// overwrite.  nullptr when none is kept (`cap` or `at` <= 0, or `pick` refuses the new one) or one at `at` exists
/// (touched, and made shared if `shared`).  DeepSeek V4.1's marks and Qwen3.8's paged checkpoints use it.
template <class Point, class Pick>
Point* make_restore_point_room(std::vector<Point>& points, uint64_t& clock, int64_t at, bool shared, int cap,
                               Pick&& pick) {
    if (cap <= 0 || at <= 0)
        return nullptr;
    if (Point* there = touch_restore_point(points, clock, at)) {
        there->shared = there->shared || shared;
        return nullptr;
    }
    if ((int) points.size() >= cap) {
        std::vector<MarkUse> u;
        for (const Point& x : points)
            u.push_back({x.pos, x.shared, x.used});
        u.push_back({at, shared, clock + 1});
        const size_t k = (size_t) pick(u);
        if (k >= points.size())
            return nullptr;
        std::rotate(points.begin() + (std::ptrdiff_t) k, points.begin() + (std::ptrdiff_t) k + 1, points.end());
    } else
        points.emplace_back();
    Point& c = points.back();
    c.pos = at;
    c.shared = shared;
    c.used = ++clock;
    return &c;
}

}  // namespace strata::core
