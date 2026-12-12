// include/strata/common/serve/step_telemetry.hpp - the BSTAT and PSTAT lines (contracts/requests.md) that the server's
// dashboards read: how full the paged engine's decode windows are, and how long each card of a layer split holds a
// pipeline group. Counted on the host without GPU waits or events.
#pragma once

#include "strata/common/spec/step.hpp"

#include <chrono>
#include <cstdint>
#include <optional>
#include <vector>

namespace strata::serve {

/// Monitor only. A layer estimate can be ahead of the completed chunks of a layer-major read.
struct PromptProgress {
    using Clock = std::chrono::steady_clock;
    int64_t position;
    Clock::time_point counted;   ///< Time through which prompt_us has been counted.

    bool is_due(Clock::time_point now) const {
        return now - counted >= std::chrono::milliseconds(500);
    }

    int64_t advance(int64_t pos, Clock::time_point now) {
        counted = now;
        if (pos <= position)
            return 0;
        const int64_t added = pos - position;
        position = pos;
        return added;
    }
};

/// The decode windows of one BSTAT line.
struct WindowSample {
    int64_t windows = 0;
    int64_t rows = 0;            ///< rows the model ran, guesses included: not tokens answered
    int64_t conversations = 0;   ///< summed over the windows: each window's conversations
    int64_t elapsed_ms = 0;      ///< from the first window's start to the last one's end (at least 1)
};

/// The pipeline stages' spans of one PSTAT line.
struct StageSample {
    int64_t elapsed_us = 0;               ///< the time the sample covers (at least 1)
    std::vector<int64_t> busy_us;         ///< per stage: host time from a group's launch on it until a poll found it done
};

/// Counts a paged engine's decode windows and pipeline stage spans, and prints them as BSTAT and PSTAT lines about once
/// a second while conversations decode, and once more when they stop. Used only on PagedEngine's serve thread.
class StepTelemetry {
public:
    using Clock = std::chrono::steady_clock;

    /// Counts one window that ran `rows` from `started` until `ended`.
    void add_window(const std::vector<strata::spec::StepRow>& rows, Clock::time_point started, Clock::time_point ended);
    /// Notes that pipeline stage `stage` took a group at `now`.
    void start_stage(int stage, Clock::time_point now);
    /// Notes that a poll found stage `stage`'s group done at `now`.
    void end_stage(int stage, Clock::time_point now);
    /// Prints the samples that are due (take_windows, take_stages) after a decode step; `idle`: no conversation decodes
    /// any more.
    void print_due(bool idle);

    /// Gets the windows counted since the last sample, and starts the next, once a second separates the first window's
    /// start from the last one's end, or when `idle`; nothing when no window ran.
    std::optional<WindowSample> take_windows(bool idle);
    /// Gets the stages' spans since the sample began (at the first launch after the last one), and starts the next, a
    /// second after it began or at once when `idle` or no stage took a group since the last call (the step ran without
    /// pipeline groups).  Nothing without 2 to 16 stages, the most a PSTAT line holds.
    std::optional<StageSample> take_stages(bool idle, Clock::time_point now);

private:
    WindowSample windows_;
    Clock::time_point first_start_, last_end_;   ///< of the windows counted in windows_
    std::optional<Clock::time_point> stages_since_;   ///< when the stage sample began; empty: none began
    std::vector<int64_t> busy_us_;                    ///< per stage, the span counted so far
    std::vector<std::optional<Clock::time_point>> holding_since_;   ///< per stage, when its group was launched
    bool stage_started_ = false;                      ///< a stage took a group since take_stages last ran
};

}  // namespace strata::serve
