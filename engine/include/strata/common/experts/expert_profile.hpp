// include/strata/common/experts/expert_profile.hpp - the expert profile file (`--expert-profile`,
// `--expert-profile-save`, tools/make_profile.py): which (layer, expert) pairs the GPU expert cache holds first.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// **THE STATIC RESIDENCY PLAN, READ BACK FROM THE FILE `tools/make_profile.py` WROTE.**
///
/// `profile.bin` is `STRP`, then `version, n_layers, n_expert, slots, n_ranked`, then `n_ranked` `(layer,
/// expert)` pairs ranked by descending routing frequency, then a `n_layers x n_expert` table of each pair's rank.  A
/// profile that --expert-profile-save wrote then has `USES` and an `n_layers x n_expert` float32 table of how often
/// each pair was routed (save_learned_profile); older readers stop before it.
///
/// **WHY A PROFILE AND NOT THE COMPULSORY-MISS POLICY THIS ENGINE ALREADY HAD.**  Compulsory-miss fills with
/// the first `S` DISTINCT experts the run happens to route, which on this workload is whatever the prompt
/// touched first - it measured `h = 0.4864`.  A profile ranked by frequency over a whole trace is what the
/// plan's `0.6447` refers to, and the CPU's half of the drain is linear in `h`, so the gap is worth about
/// 4 ms of drain.  The point of reading it from a file is that a profile built on ONE prompt can be scored on
/// ANOTHER, which is the only way to know whether it transfers.
///
/// The rank table is not returned: the pairs say the same.  `use`, when given, gets the routing counts of a profile
/// that has them, and is emptied for one that has none.
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err,
                         std::vector<float>* use = nullptr);

/// Ranks EVERY (layer, expert) pair for a profile by `heat` (how often each was routed, n_layers x n_expert entries,
/// descending), then by `prior` (a profile's ranking: an expert never routed keeps its old place), then by index.
std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<float>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior);

/// Writes `ranked` in read_expert_profile's format: `STRP`, `1, n_layers, n_expert, n_ranked, n_ranked` (uint32), the
/// pairs (uint16 layer, uint16 expert), the n_layers x n_expert int32 table of each pair's rank (-1: not ranked), then,
/// unless `use` is empty, `USES` and `use` (n_layers x n_expert routing counts).  Atomically: a uniquely named
/// temporary file beside it, renamed over `path` once complete, so a reader (the next start) never sees half a file.
/// False with `err` when it could not be written.
bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err,
                          const std::vector<float>& use = {});

/// Saves what a run learned of its experts' use (--expert-profile-save) to the profile at `path`: `routed` (the
/// routings the run counted, n_layers x n_expert) is added to the counts the file holds from earlier runs, every pair
/// is ranked by its share of its layer's sum (rank_learned_profile, the file's own ranking breaking ties, or `start`,
/// the ranking the run began with, when the file is missing or for another model) and the file is replaced.  Writes
/// nothing when some layer's sum is under kLearnedProfileMinUse routings an expert, too few to rank by: one short
/// session, or layers that no run counted (a card that holds all its layers' experts picks them on the GPU, where
/// the host does not count them).  Gets what it did, for the log.
std::string save_learned_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                                 const std::vector<float>& routed,
                                 const std::vector<std::pair<int32_t, int32_t>>& start);

/// The least routings an expert of each layer, on average, that save_learned_profile ranks by: below it, one short
/// session's luck would decide the order of most experts.
constexpr double kLearnedProfileMinUse = 8;

/// Reads DeepSeek's per-expert routing counts: `STRP`, `2, n_rows, n_expert, 0, 0` (uint32), then `n_rows x
/// n_expert` uint32 counts (one row per layer, the drafter's blocks after the layers).  A file without `STRP` (before
/// version 2) is the counts alone and gives its whole rows; the caller decides whether that many rows fit its model.
/// The STRP prefix is reserved, including in legacy files.
/// Rejects more than `max_rows` before allocating. Returns false with `err` if the file cannot be used.
bool read_expert_counts(const std::string& path, int64_t n_expert, uint32_t max_rows,
                        std::vector<uint32_t>& counts, std::string& err);

/// Writes `counts` (n_rows x n_expert) in read_expert_counts' version 2 format, atomically like write_expert_profile.
bool write_expert_counts(const std::string& path, int64_t n_rows, int64_t n_expert,
                         const std::vector<uint32_t>& counts, std::string& err);

}  // namespace strata::core
