// src/common/serve/step_telemetry.cpp - the BSTAT and PSTAT lines (step_telemetry.hpp).
#include "strata/common/serve/step_telemetry.hpp"

#include "strata/common/serve/request_output.hpp"

#include <algorithm>
#include <string>

namespace strata::serve {

namespace {
constexpr auto kSamplePeriod = std::chrono::seconds(1);
constexpr size_t kMaxStages = 16;   ///< the most stages a PSTAT line holds (strata_common/engine_client.py)

/// Converts host scheduling intervals to the PSTAT protocol's time unit.
int64_t get_us(StepTelemetry::Clock::duration d);
}  // namespace

void StepTelemetry::add_window(const std::vector<strata::spec::StepRow>& rows, Clock::time_point started,
                               Clock::time_point ended) {
    if (rows.empty())
        return;
    if (windows_.windows == 0 || started < first_start_)
        first_start_ = started;
    last_end_ = std::max(last_end_, ended);
    ++windows_.windows;
    windows_.rows += (int64_t) rows.size();
    strata::spec::for_each_window(rows, [this](size_t, size_t) { ++windows_.conversations; });
}

void StepTelemetry::start_stage(int stage, Clock::time_point now) {
    if (stage < 0 || (size_t) stage >= kMaxStages)
        return;
    if ((size_t) stage >= holding_since_.size()) {
        holding_since_.resize((size_t) stage + 1);
        busy_us_.resize((size_t) stage + 1);
    }
    if (!stages_since_)
        stages_since_ = now;
    holding_since_[(size_t) stage] = now;
    stage_started_ = true;
}

void StepTelemetry::end_stage(int stage, Clock::time_point now) {
    if (stage < 0 || (size_t) stage >= holding_since_.size() || !holding_since_[(size_t) stage])
        return;
    busy_us_[(size_t) stage] += get_us(now - *holding_since_[(size_t) stage]);
    holding_since_[(size_t) stage].reset();
}

void StepTelemetry::print_due(bool idle) {
    if (const std::optional<WindowSample> w = take_windows(idle))
        print_response("BSTAT %lld %lld %lld %lld\n", (long long) w->windows, (long long) w->rows,
                       (long long) w->conversations, (long long) w->elapsed_ms);
    if (const std::optional<StageSample> s = take_stages(idle, Clock::now())) {
        std::string line = "PSTAT " + std::to_string(s->busy_us.size()) + " " + std::to_string(s->elapsed_us);
        for (const int64_t busy : s->busy_us)
            line += " " + std::to_string(busy);
        print_response("%s\n", line.c_str());
    }
}

std::optional<WindowSample> StepTelemetry::take_windows(bool idle) {
    if (windows_.windows == 0 || (!idle && last_end_ - first_start_ < kSamplePeriod))
        return std::nullopt;
    WindowSample sample = windows_;
    sample.elapsed_ms =
        std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(last_end_ - first_start_).count());
    windows_ = {};
    last_end_ = {};
    return sample;
}

std::optional<StageSample> StepTelemetry::take_stages(bool idle, Clock::time_point now) {
    const bool stopped = idle || !stage_started_;
    stage_started_ = false;
    if (!stages_since_ || (!stopped && now - *stages_since_ < kSamplePeriod))
        return std::nullopt;
    StageSample sample{std::max<int64_t>(1, get_us(now - *stages_since_)), {}};
    for (size_t k = 0; k < holding_since_.size(); ++k) {
        if (holding_since_[k]) {
            busy_us_[k] += get_us(now - *holding_since_[k]);
            holding_since_[k] = now;
        }
    }
    for (int64_t& busy : busy_us_) {
        sample.busy_us.push_back(std::clamp<int64_t>(busy, 0, sample.elapsed_us));
        busy = 0;
    }
    if (stopped) {
        stages_since_.reset();
        std::fill(holding_since_.begin(), holding_since_.end(), std::nullopt);
    } else
        stages_since_ = now;
    if (sample.busy_us.size() < 2)
        return std::nullopt;
    return sample;
}

namespace {
int64_t get_us(StepTelemetry::Clock::duration d) {
    return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
}
}  // namespace

}  // namespace strata::serve
