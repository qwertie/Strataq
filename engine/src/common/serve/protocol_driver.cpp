// src/common/serve/protocol_driver.cpp - an engine program without a model or GPU, for app/tests/engine.test.ts: the
// real protocol around a pretend model whose steps only sleep. `--step-ms N` (default 5) is the length of a step and of
// a prompt chunk; `--preempt` preempts each request once, after three tokens.
#include "strata/common/serve/memory_report.hpp"
#include "strata/common/serve/protocol.hpp"
#include "strata/common/serve/request.hpp"

#include <algorithm>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

using namespace strata::serve;
using strata::Json;

namespace {
/// A generation: it answers with its first prompt token over and over.
struct Request {
    std::string id;
    int64_t token = 0, prompt = 0, most = 0, produced = 0;
};

/// The pretend engine's state, which only the model thread changes; `published` is its last report.
struct Driver {
    Protocol& protocol = get_protocol();
    int step_ms = 5;
    bool preempts = false;
    int64_t rows = 2;
    std::vector<Request> running;
    std::set<std::string> preempted;
    std::string published;   ///< written before a step, read on the status thread during it

    void serve();
    bool run_command(const Command& command);
    void start_request(const Command& command);
    void step();
    void finish(const Request& r, const char* why);
    void publish();
    void sleep_step() { std::this_thread::sleep_for(std::chrono::milliseconds(step_ms)); }
};
}  // namespace

int main(int argc, char** argv) {
    Driver driver;
    for (int i = 1; i < argc; ++i)
        if (const std::string arg = argv[i]; arg == "--step-ms" && i + 1 < argc)
            driver.step_ms = std::atoi(argv[++i]);
        else if (arg == "--preempt")
            driver.preempts = true;
    driver.serve();
    return 0;
}

namespace {
void Driver::serve() {
    protocol.start_status("Pretending to load");
    sleep_step();
    protocol.set_doing("");
    publish();
    protocol.set_hooks({[](Json& status) { status.add("decode", Json::object().add("steps", 0)); },
                        [this](const Command&) -> std::optional<Json> {
                            return Json::object().add("ageMs", 1).add("done", Json::raw(published));
                        }});
    protocol.write_line("ready", Json::object().add("maxContext", 8192).add("info", Json::object().add("slots", 2)));
    protocol.start_input();
    for (Command command;;)
        if (running.empty() ? protocol.next(command) : protocol.try_next(command))
            run_command(command);
        else if (protocol.is_ending() && running.empty())
            break;
        else
            step();
    protocol.set_hooks({});
}

bool Driver::run_command(const Command& command) {
    if (command.name == "generate")
        start_request(command);
    else if (command.is_query())
        protocol.answer_queries();
    else if (command.name == "set" && command.find("rows")) {
        rows = std::atoll(command.find("rows")->c_str());
        publish();
        protocol.finish(command.id, Json::raw(published));
    } else
        protocol.refuse(command.id, "expected rows, not " +
                                        (command.args.empty() ? command.name : command.args[0].first));
    return true;
}

void Driver::start_request(const Command& command) {
    std::vector<int64_t> ids;
    std::string err;
    const std::string* const tokens = command.find("tokens");
    const std::string* const most = command.find("max_new");
    if (!tokens || !most || !parse_i64_list(tokens->c_str(), ids, err)) {
        protocol.refuse(command.id, "malformed request");
        return;
    }
    const Request r{command.id, ids[0], (int64_t) ids.size(), std::atoll(most->c_str())};
    protocol.set_reading(r.id, 0, r.prompt, 0);
    sleep_step();
    if (protocol.should_stop(r.id)) {
        finish(r, "cancel");
        return;
    }
    protocol.set_generating(r.id);
    running.push_back(r);
}

void Driver::step() {
    sleep_step();
    std::erase_if(running, [&](Request& r) {
        if (protocol.should_stop(r.id)) {
            finish(r, "cancel");
            return true;
        }
        protocol.write_event(r.id, Json::object().add("tokens", Json::array().add(r.token)));
        ++r.produced;
        const bool gives_way = preempts && r.produced == 3 && preempted.insert(r.id).second;
        if (gives_way || r.produced == r.most)
            finish(r, gives_way ? "preempted" : "length");
        return gives_way || r.produced == r.most;
    });
}

void Driver::finish(const Request& r, const char* why) {
    protocol.finish(r.id, Json::object().add("produced", r.produced).add("promptTokens", r.prompt).add("promptMs", 1)
        .add("decodeMs", 1).add("finish", why));
}

void Driver::publish() {
    MemoryReport report;
    report.add_settings({{"rows", rows}});
    published = format_memory_report(report).text();
}
}  // namespace
