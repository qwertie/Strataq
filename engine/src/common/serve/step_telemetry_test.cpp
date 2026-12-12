#include "strata/common/serve/step_telemetry.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
void check(bool value, const char* description) {
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}
}  // namespace

int main() {
    using strata::serve::StepTelemetry;
    using strata::spec::StepRow;
    using std::chrono::milliseconds;
    const StepTelemetry::Clock::time_point t0{};
    {
        const int64_t saved = 100;
        strata::serve::PromptProgress progress{saved, t0};
        check(!progress.is_due(t0 + milliseconds(499)), "a fast layer needs no report");
        check(progress.is_due(t0 + milliseconds(500)), "report at the first layer boundary after half a second");
        check(progress.advance(850, t0 + milliseconds(500)) == 750, "exclude the reused prefix");
        check(!progress.is_due(t0 + milliseconds(999)), "restart the interval after reporting");
        check(progress.advance(600, t0 + milliseconds(1000)) == 0 && progress.position == 850,
              "the first completed sub-chunk can trail the layer estimate");
        check(progress.advance(1100, t0 + milliseconds(1100)) == 250, "count only the remainder at chunk end");
    }
    // two conversations: three rows of session 0 (a token and two guesses), one of session 1
    const std::vector<StepRow> rows{{0, 1, 10}, {0, 2, 11}, {0, 3, 12}, {1, 4, 20}};
    {
        StepTelemetry t;
        check(!t.take_windows(true), "no window, no sample");
        t.add_window(rows, t0, t0 + milliseconds(300));
        t.add_window({}, t0, t0 + milliseconds(900));
        check(!t.take_windows(false), "a sample is not due before a second has passed");
        t.add_window({rows[3]}, t0 + milliseconds(700), t0 + milliseconds(1000));
        const auto w = t.take_windows(false);
        check(w && w->windows == 2 && w->rows == 5 && w->conversations == 3 && w->elapsed_ms == 1000,
              "a sample counts the windows that ran rows, their rows and conversations, start to end");
        check(!t.take_windows(true), "the counts start over after a sample");
        t.add_window(rows, t0 + milliseconds(2000), t0 + milliseconds(2000));
        const auto idle = t.take_windows(true);
        check(idle && idle->windows == 1 && idle->elapsed_ms == 1, "a partial sample at idle lasts at least 1 ms");
    }
    {
        StepTelemetry t;
        check(!t.take_stages(false, t0), "no stage, no sample");
        t.start_stage(0, t0);
        t.end_stage(0, t0 + milliseconds(400));
        t.start_stage(1, t0 + milliseconds(400));
        check(!t.take_stages(false, t0 + milliseconds(500)), "a stage sample is not due before a second");
        t.start_stage(0, t0 + milliseconds(500));
        t.end_stage(0, t0 + milliseconds(900));
        const auto s = t.take_stages(false, t0 + milliseconds(1000));
        check(s && s->elapsed_us == 1000000 && s->busy_us == std::vector<int64_t>({800000, 600000}),
              "a stage still holding a group counts until the sample");
        t.start_stage(0, t0 + milliseconds(1200));
        t.end_stage(1, t0 + milliseconds(1500));
        t.end_stage(0, t0 + milliseconds(1500));
        const auto next = t.take_stages(false, t0 + milliseconds(2000));
        check(next && next->busy_us == std::vector<int64_t>({300000, 500000}),
              "the next sample counts the held stage from the last one");
        const auto ended = t.take_stages(false, t0 + milliseconds(2100));
        check(ended && ended->elapsed_us == 100000 && ended->busy_us == std::vector<int64_t>({0, 0}),
              "no launch since the last call ends the sample at once");
        t.start_stage(0, t0 + milliseconds(3000));
        t.end_stage(0, t0 + milliseconds(3100));
        const auto alone = t.take_stages(true, t0 + milliseconds(3200));
        check(alone && alone->elapsed_us == 200000 && alone->busy_us[0] == 100000 && alone->busy_us[1] == 0,
              "after a stop, the next sample begins at the next launch and is printed at idle");
    }
    {
        StepTelemetry t;
        t.start_stage(0, t0);
        t.end_stage(0, t0 + milliseconds(10));
        check(!t.take_stages(true, t0 + milliseconds(20)), "one stage is not a pipeline");
        t.start_stage(16, t0);
        check(!t.take_stages(true, t0 + milliseconds(20)), "a PSTAT line holds at most 16 stages");
    }
    std::puts("step_telemetry_test: ok");
    return 0;
}
