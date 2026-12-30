// Checks paged option choices and prompt-order environment precedence without starting a model or GPU runtime.
#include "strata/base/settings.hpp"
#include "strata/common/serve/paged_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>

namespace {
/// Stops the test at the first failed condition.
void check(bool ok, const char* description);
/// Parses one option into fresh PagedSettings, then removes it from strata::settings(), and verifies that unowned
/// arguments survive.
int parse_option(const char* flag, const char* value);
}  // namespace

int main() {
    {   // what set_planned_draft_defaults chooses, and that it leaves what was given
        strata::serve::PagedSettings alone, beside, one, given;
        alone.step.lookahead = beside.step.lookahead = -1;
        one.step.lookahead = 1;
        given.step.lookahead = 3;
        strata::serve::set_planned_draft_defaults(alone, false);
        check(alone.suffix_draft == 0 && alone.step.lookahead == 0, "no drafter: no guesses");
        strata::serve::set_planned_draft_defaults(beside, true);
        check(beside.suffix_draft == 3 && beside.step.lookahead == 7, "a drafter: its guesses and lookups");
        strata::serve::set_planned_draft_defaults(one, true);
        check(one.suffix_draft == 0 && one.step.lookahead == 1, "one guess: no lookups, for early launch");
        strata::serve::set_planned_draft_defaults(given, true);
        check(given.suffix_draft == 3 && given.step.lookahead == 3, "a given lookahead stays");
    }
    for (const char* flag : {"--copy-back", "--remote-experts", "--prompt-order", "--drafter",
                             "--save-on-shutdown"}) {
        for (const char* value : {"auto", "on", "off", "layer", "chunk", "", "AUTO", "a", "on|off",
                                  "auto|on", "auto|layer", "|on", "off|"}) {
            const std::string f = flag, v = value;
            const bool valid = v.empty() ||   // (an empty value is none: the setting keeps its default)
                (f == "--prompt-order" ? v == "auto" || v == "layer" || v == "chunk" :
                 v == "on" || v == "off" ||
                     (v == "auto" && (f == "--copy-back" || f == "--remote-experts" || f == "--drafter")));
            check(parse_option(flag, value) == (valid ? -1 : 2), "word-choice acceptance");
        }
    }
    for (const char* value : {"exact", "speculative", "typical", "lower-temperature", "top-75", "top-0", "top-100",
                              "on", ""}) {
        const std::string v = value;
        const bool valid = v != "top-0" && v != "top-100" && v != "on";   // (empty: the model's rule)
        check(parse_option("--draft-rule", value) == (valid ? -1 : 2), "draft-rule acceptance");
    }
    {   // --expert-half-life -1 keeps the popularity decay unset, as when it is not given
        strata::serve::PagedSettings settings;
        std::string program = "paged_start_test", flag = "--expert-half-life", value = "-1";
        char* argv[] = {program.data(), flag.data(), value.data(), nullptr};
        int argc = 3;
        check(strata::serve::take_paged_options(argc, argv, program, settings) == -1 &&
                  settings.popularity_decay == 0, "expert-half-life -1");
        strata::settings().unset("expert-half-life");
    }
    const auto label = strata::serve::get_expert_labels(40);
    check(label({39, 7}, 1 << 20).category == "experts", "trunk experts' category");
    check(label({40, 7}, 1 << 20).category == "drafter_experts", "drafter experts' category");
    const char* const names[] = {"prefill-layer-major", "lm-hip", "ds4-layer-major"};
    for (const char* order : {"auto", "layer", "chunk"}) {
        strata::serve::PagedSettings settings;
        char program[] = "paged_start_test", flag[] = "--prompt-order";
        std::string value = order;
        char* argv[] = {program, flag, value.data(), nullptr};
        int argc = 3;
        check(strata::serve::take_paged_options(argc, argv, program, settings) == -1, "parse prompt order");
        check(settings.prompt_order == order, "store prompt order");
        for (const char* name : names)
            strata::settings().unset(name);
        strata::serve::set_paged_runtime_env(settings, false);
        for (const char* name : names) {
            const char* actual = std::getenv(strata::get_variable_name(name).c_str());
            check(settings.prompt_order == "auto" ? actual == nullptr :
                  actual != nullptr && std::string(actual) == (settings.prompt_order == "layer" ? "1" : "0"),
                  "map prompt order");
        }
        for (const char* explicit_value : {"0", "1", "-2"}) {
            for (const char* name : names)
                strata::settings().set(name, explicit_value);
            strata::serve::set_paged_runtime_env(settings, false);
            for (const char* name : names)
                check(std::string(std::getenv(strata::get_variable_name(name).c_str())) == explicit_value,
                      "keep explicit environment");
        }
    }
    {   // more HIP queues for a drafter beside early launch, unless the person chose a number
        strata::serve::PagedSettings settings;
        strata::settings().unset("GPU_MAX_HW_QUEUES");
        strata::serve::set_paged_runtime_env(settings, false, false);
        check(std::getenv("GPU_MAX_HW_QUEUES") == nullptr, "no queues asked for without a drafter");
        strata::serve::set_paged_runtime_env(settings, false, true);
        check(std::string(std::getenv("GPU_MAX_HW_QUEUES")) == "16", "queues for a drafter beside early launch");
        strata::settings().set("GPU_MAX_HW_QUEUES", "2");
        strata::serve::set_paged_runtime_env(settings, false, true);
        check(std::string(std::getenv("GPU_MAX_HW_QUEUES")) == "2", "keep the person's queues");
        strata::settings().unset("GPU_MAX_HW_QUEUES");
    }
    {   // --concurrent's default: --batch where given, else 3, at most the rows
        using strata::serve::get_default_concurrent;
        check(get_default_concurrent(0, 8) == 3 && get_default_concurrent(0, 2) == 2 &&
                  get_default_concurrent(0, 0) == 1 && get_default_concurrent(5, 8) == 5,
              "concurrent default");
    }
    {   // a pool that did not open names its card, its size, the GPU's room and the pool's reason
        strata::serve::PagedCard card;
        card.id = "gpu0";
        strata::serve::CardPoolPlan plan;
        plan.bytes = 3ull << 30;
        plan.room = 4ull << 30;
        check(strata::serve::get_gpu_pool_error(card, plan, "the memory had room for 10 of 12 chunks") ==
                  "the page pool of gpu0 did not open with 3.00 GiB (the GPU had room for 4.00 GiB): the memory had "
                  "room for 10 of 12 chunks. Close other programs, or ask for a smaller pool (--gpu-mib)",
              "pool error");
    }
    {   // memory running out ends the engine with exit code 1, and other exit codes pass through
        char program[] = "paged_start_test";
        char* argv[] = {program, nullptr};
        check(strata::serve::run_paged_main("paged_start_test", [](int, char**) -> int { throw std::bad_alloc(); },
                                            1, argv) == 1, "out of memory");
        check(strata::serve::run_paged_main("paged_start_test", [](int, char**) { return 7; }, 1, argv) == 7,
              "exit code");
    }
    std::puts("paged_start_test: passed");
    return 0;
}

namespace {
void check(bool ok, const char* description) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

int parse_option(const char* flag, const char* value) {
    std::string program = "paged_start_test", option = flag, word = value, unowned = "--model-option";
    char* argv[] = {program.data(), option.data(), word.data(), unowned.data(), nullptr};
    int argc = 4;
    strata::serve::PagedSettings settings;
    const int status = strata::serve::take_paged_options(argc, argv, program, settings);
    strata::settings().unset(option.c_str() + 2);   // (the settings outlive one start)
    if (status == -1)
        check(argc == 2 && std::string(argv[1]) == unowned, "preserve unowned arguments");
    return status;
}
}  // namespace
