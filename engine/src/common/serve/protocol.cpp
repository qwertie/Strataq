// src/common/serve/protocol.cpp - see protocol.hpp.
#include "strata/common/serve/protocol.hpp"

#include "strata/base/platform/aux_cpus.hpp"
#include "strata/base/platform/thread_name.hpp"

#include <algorithm>
#include <csignal>
#include <cstdio>

#if defined(_WIN32)
#include <io.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

namespace strata::serve {

namespace {
double get_ms(Command::Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
bool is_id(std::string_view text);
/// Writes one whole line to standard output; lines of several threads do not mix.
void print_line(const std::string& text);
/// Gets the next line of standard input without its end; false at the end of the input.
bool read_line(std::string& out);
}  // namespace

const std::string* Command::find(std::string_view arg) const {
    for (const auto& [name, value] : args)
        if (name == arg)
            return &value;
    return nullptr;
}

std::string parse_command(const std::string& line, Command& out) {
    out = {};
    std::string_view rest = line;
    const auto take_word = [&rest] {
        rest.remove_prefix(std::min(rest.find_first_not_of(' '), rest.size()));
        const std::string_view word = rest.substr(0, rest.find(' '));
        rest.remove_prefix(word.size());
        return word;
    };
    out.name = take_word();
    if (out.name == "quit")
        return {};
    out.id = take_word();
    if (!is_id(out.id)) {
        out.id.clear();
        return "expected <command> <id> [name=value ...]";
    }
    for (std::string_view word = take_word(); !word.empty(); word = take_word()) {
        const size_t eq = word.find('=');
        if (eq == 0)
            return out.name + " takes name=value words, not \"" + std::string(word.substr(0, 80)) + "\"";
        out.args.emplace_back(word.substr(0, eq), eq == std::string_view::npos ? "" : word.substr(eq + 1));
    }
    return {};
}

Protocol& get_protocol() {
    static Protocol& protocol = *new Protocol;   // (never destroyed: its threads run until the process ends)
    return protocol;
}

void Protocol::start_status(const std::string& doing) {
#ifdef SIGPIPE
    // A write to a pipe that no one reads any more ends the process at once on Linux, before it could save its
    // conversations; ignored, the write fails instead (Windows has no such signal: the write just fails)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    set_doing(doing);
    std::thread([this] { run_status(); }).detach();
}

void Protocol::start_input() {
    std::thread([this] { read_commands(); }).detach();
}

void Protocol::set_hooks(Hooks hooks) {
    const std::lock_guard lock(hooks_mutex_);
    hooks_ = std::move(hooks);
}

void Protocol::set_doing(const std::string& text) {
    const std::lock_guard lock(state_);
    if (text == doing_)
        return;
    doing_ = text;
    if (step_since_)
        step_since_ = Clock::now();
    hurry_status();
}

void Protocol::set_reading(const std::string& id, int64_t read, int64_t total, int64_t reused) {
    const std::lock_guard lock(state_);
    if (Request* const r = find_request(id)) {
        if (std::string_view(r->state) != "reading" || r->read != read)   // (else the model got no further)
            step_since_ = Clock::now();
        r->state = "reading";
        r->read = read;
        r->total = total;
        r->reused = reused;
    }
}

void Protocol::set_generating(const std::string& id) {
    const std::lock_guard lock(state_);
    if (Request* const r = find_request(id))
        r->state = "generating";
}

bool Protocol::next(Command& out) {
    std::unique_lock lock(state_);
    step_since_.reset();
    commands_changed_.wait(lock, [&] { return !commands_.empty() || ending_; });
    if (commands_.empty())
        return false;
    take_front(out);
    return true;
}

bool Protocol::try_next(Command& out) {
    const std::lock_guard lock(state_);
    step_since_ = Clock::now();
    if (commands_.empty())
        return false;
    take_front(out);
    return true;
}

void Protocol::wait_for_command(std::chrono::milliseconds timeout) {
    std::unique_lock lock(state_);
    commands_changed_.wait_for(lock, timeout, [&] { return !commands_.empty() || ending_; });
}

bool Protocol::is_waiting(std::string_view name) const {
    const std::lock_guard lock(state_);
    return std::any_of(commands_.begin(), commands_.end(), [&](const Command& c) { return c.name == name; });
}

bool Protocol::is_ending() const {
    const std::lock_guard lock(state_);
    return ending_;
}

bool Protocol::should_stop(const std::string& id) const {
    const std::lock_guard lock(state_);
    return ending_ || std::any_of(requests_.begin(), requests_.end(),
                                  [&](const Request& r) { return r.cancelled && r.id == id; });
}

void Protocol::write_event(const std::string& id, const Json& fields) {
    print_line(Json::object().add("id", id).add_all(fields).text());
}

void Protocol::finish(const std::string& id, const Json& done) {
    forget_request(id);
    write_event(id, Json::object().add("done", done));
}

void Protocol::refuse(const std::string& id, const std::string& why) {
    std::fprintf(stderr, "warning: refused %s: %s\n", id.c_str(), why.c_str());   // (not an engine's `error:`)
    forget_request(id);
    write_event(id, Json::object().add("error", why));
}

void Protocol::write_line(std::string_view name, const Json& value) {
    print_line(Json::object().add(name, value).text());
}

void Protocol::read_commands() {
    platform::name_this_thread("strata-stdin");
    aux_cpus::pin_current_thread();
    for (std::string line; read_line(line);)
        accept(line);
    accept("quit");   // (the server closes the input after its quit, or it is gone and no one reads the answers)
}

void Protocol::accept(const std::string& line) {
    Command command;
    std::string why = parse_command(line, command);
    if (command.name.empty())
        return;
    command.received = Clock::now();
    {
        const std::lock_guard lock(state_);
        Request* const request = find_request(command.id);
        if (command.name == "quit") {
            ending_ = true;
        } else if (command.name == "cancel") {
            if (request)
                request->cancelled = true;
            return;
        } else if (why.empty() && command.name == "generate") {
            if (request)
                why = "request " + command.id + " has not ended yet";
            else
                requests_.push_back({command.id});
        }
        if (why.empty() && command.name != "quit")
            commands_.push_back(std::move(command));
        hurry_status();
        commands_changed_.notify_one();
    }
    if (!why.empty())
        write_event(command.id, Json::object().add("error", why));   // (not refuse: it would end the first request)
}

void Protocol::run_status() {
    platform::name_this_thread("strata-status");
    aux_cpus::pin_current_thread();
    for (;;) {
        {
            std::unique_lock lock(state_);
            Clock::time_point until = next_status_;
            for (const Command& c : commands_)
                if (c.is_query() && c.received + kQueryPatience > Clock::now())
                    until = std::min(until, c.received + kQueryPatience);
            status_due_.wait_until(lock, until);
        }
        answer_queries(kQueryPatience);
        const std::lock_guard hooks_lock(hooks_mutex_);
        std::unique_lock lock(state_);
        const Clock::time_point now = Clock::now();
        if (now < next_status_)
            continue;
        Json status = describe_status(now);
        last_status_ = now;
        next_status_ = now + kStatusPeriod;
        lock.unlock();
        if (hooks_.add_totals)
            hooks_.add_totals(status);
        write_line("status", status);
    }
}

void Protocol::answer_queries(std::chrono::milliseconds patience) {
    const std::lock_guard hooks_lock(hooks_mutex_);
    if (!hooks_.answer_from_published)
        return;
    std::vector<Command> queries;
    {
        const std::lock_guard lock(state_);
        std::erase_if(commands_, [&, now = Clock::now()](Command& c) {
            if (!c.is_query() || now - c.received < patience)
                return false;
            queries.push_back(std::move(c));
            return true;
        });
    }
    for (const Command& query : queries)
        if (const std::optional<Json> answer = hooks_.answer_from_published(query))
            write_event(query.id, *answer);
        else
            refuse(query.id, "the engine has no report to answer from yet");
}

Json Protocol::describe_status(Clock::time_point now) const {
    Json status = Json::object();
    status.add("seconds", std::round(get_ms(now - started_)) / 1000);
    if (!doing_.empty())
        status.add("doing", doing_);
    if (step_since_)
        status.add("stepMs", (int64_t) get_ms(now - *step_since_));
    if (const auto waiting = std::count_if(commands_.begin(), commands_.end(),
                                           [](const Command& c) { return c.name != "generate"; }))
        status.add("waiting", (int64_t) waiting);
    Json requests = Json::array();
    for (const Request& r : requests_) {
        Json one = Json::object().add("id", r.id).add("state", r.state);
        if (r.total > 0)
            one.add("read", r.read).add("total", r.total).add("reused", r.reused);
        requests.add(one);
    }
    return requests.is_empty() ? status : status.add("requests", requests);
}

void Protocol::hurry_status() {
    next_status_ = std::min(next_status_, std::max(Clock::now(), last_status_ + kStatusGap));
    status_due_.notify_one();
}

void Protocol::take_front(Command& out) {
    out = commands_.front();
    if (!out.is_query())
        commands_.pop_front();
    step_since_ = Clock::now();
}

Protocol::Request* Protocol::find_request(const std::string& id) {
    const auto found = std::find_if(requests_.begin(), requests_.end(), [&](const Request& r) { return r.id == id; });
    return found == requests_.end() ? nullptr : &*found;
}

void Protocol::forget_request(const std::string& id) {
    const std::lock_guard lock(state_);
    if (std::erase_if(requests_, [&](const Request& r) { return r.id == id; }))
        hurry_status();
}

namespace {
bool is_id(std::string_view text) {
    return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '-';
    });
}

void print_line(const std::string& text) {
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

bool read_line(std::string& out) {
    // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for stdin's lock,
    // which getline holds while it waits for input - an engine ending on an error (every std::exit) would hang in
    // exit() on Linux, and the server would wait for it forever
    static std::string buffer;   // (one thread reads)
    static size_t searched = 0;  // (a prompt's line comes in many reads: each part is searched once)
    char chunk[65536];
    for (;;) {
        if (const size_t end = buffer.find('\n', searched); end != std::string::npos) {
            out.assign(buffer, 0, end);
            buffer.erase(0, end + 1);
            searched = 0;
            if (!out.empty() && out.back() == '\r')
                out.pop_back();
            return true;
        }
        searched = buffer.size();
#if defined(_WIN32)
        const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
        const ssize_t n = ::read(0, chunk, sizeof chunk);
        if (n < 0 && errno == EINTR)
            continue;
#endif
        if (n <= 0) {
            out = std::exchange(buffer, {});
            searched = 0;
            return !out.empty();
        }
        buffer.append(chunk, (size_t) n);
    }
}
}  // namespace

}  // namespace strata::serve
