// strata/common/serve/protocol.hpp - an engine program's side of docs/contracts/protocol.md: the commands it reads
// on standard input, the JSON lines it writes on standard output, and its status line.
//
// Two threads of its own keep the program responsive while the model thread is inside a step that takes seconds: one
// reads commands, the other writes the status line and answers the queries that the model thread is too busy for.
#pragma once

#include "strata/base/json.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace strata::serve {

/// One command line: `<name> <id> [arg=value ...]`.
struct Command {
    using Clock = std::chrono::steady_clock;
    std::string name, id;
    std::vector<std::pair<std::string, std::string>> args;   ///< in the line's order
    Clock::time_point received{};

    /// Gets the value of argument `arg`, or null when it is not given.
    const std::string* find(std::string_view arg) const;
    /// Tells whether an old report answers it as well as a fresh one: it reads the engine's state and changes nothing.
    bool is_query() const { return name == "memory" || name == "context"; }
};

/// Splits `line` into `out`; gets why it is not a command, or an empty string.
std::string parse_command(const std::string& line, Command& out);

/// The program's end of the protocol. There is one a program (get_protocol); its functions may be called on any thread.
class Protocol {
public:
    using Clock = Command::Clock;
    /// How often a status line comes, how soon after the last one an event may bring the next, and how long a query
    /// waits for the model thread.
    static constexpr std::chrono::milliseconds kStatusPeriod{500}, kStatusGap{50}, kQueryPatience{100};

    /// What the engine lends the status thread while it serves.
    struct Hooks {
        /// Adds the running totals (`gpus`, `decode`, `prefill`) to a status line.
        std::function<void(Json& status)> add_totals;
        /// Answers a query (Command::is_query) from what the model thread published last; nothing when it published
        /// none. Must not wait for the model thread.
        std::function<std::optional<Json>(const Command&)> answer_from_published;
    };

    /// Starts the status line, which says that the program is `doing` something (set_doing), before the model loads.
    void start_status(const std::string& doing);
    /// Starts reading commands. The end of standard input counts as `quit`.
    void start_input();
    /// Lends (or with {} takes back) the hooks; returns once the status thread no longer uses the former ones.
    void set_hooks(Hooks hooks);

    // ---- what the status line says

    /// Says what the program is doing besides its requests, in plain words ("" when nothing). New words count as
    /// getting further.
    void set_doing(const std::string& text);
    /// Says that request `id` reads its prompt: `read` of `total` tokens are in the model, `reused` of them from
    /// before.
    void set_reading(const std::string& id, int64_t read, int64_t total, int64_t reused);
    void set_generating(const std::string& id);

    // ---- the model thread's commands

    /// Takes the oldest waiting command, waiting for one; false once the program should end and none waits. A query
    /// stays in the queue, so that the status thread can answer it if the model thread gets stuck before
    /// answer_queries.
    bool next(Command& out);
    /// Takes the oldest waiting command if there is one.
    bool try_next(Command& out);
    /// Waits until a command waits or `timeout` has passed.
    void wait_for_command(std::chrono::milliseconds timeout);
    /// Answers, from what the model thread published last, the queries that have waited for `patience`.
    void answer_queries(std::chrono::milliseconds patience = {});
    /// Tells whether a command called `name` waits.
    bool is_waiting(std::string_view name) const;
    /// Tells whether `quit` or the end of standard input has come.
    bool is_ending() const;
    /// Tells whether request `id` should stop: it was cancelled, or the program is ending.
    bool should_stop(const std::string& id) const;

    // ---- replies

    /// Writes `{"id":<id>, ...fields}`: an event of a request.
    void write_event(const std::string& id, const Json& fields);
    /// Ends command `id` with `done`.
    void finish(const std::string& id, const Json& done);
    /// Ends command `id` with an error, which goes to the log too.
    void refuse(const std::string& id, const std::string& why);
    /// Writes `{<name>: <value>}`, a line that belongs to no command (`ready`).
    void write_line(std::string_view name, const Json& value);

private:
    /// An unfinished `generate`, from the moment its line was read.
    struct Request {
        std::string id;
        const char* state = "waiting";
        int64_t read = 0, total = 0, reused = 0;
        bool cancelled = false;
    };

    void read_commands();
    void accept(const std::string& line);
    void run_status();
    Json describe_status(Clock::time_point now) const;
    /// Brings the next status line forward (state_ locked).
    void hurry_status();
    void take_front(Command& out);
    Request* find_request(const std::string& id);
    /// Forgets request `id`, before the line that ends it is written: the app may send the same id again after that.
    void forget_request(const std::string& id);

    const Clock::time_point started_ = Clock::now();
    mutable std::mutex state_;   ///< guards everything below but hooks_
    std::condition_variable commands_changed_, status_due_;
    std::deque<Command> commands_;
    std::vector<Request> requests_;
    std::string doing_;
    Clock::time_point last_status_{}, next_status_{};
    /// When the model thread last got further (looked for a command, read a part of a prompt, or said that it does
    /// something new); none while it waits.
    std::optional<Clock::time_point> step_since_;
    bool ending_ = false;
    std::mutex hooks_mutex_;     ///< held while a hook runs; taken before state_
    Hooks hooks_;
};

/// Gets the program's protocol. It lives until the process ends, as its threads do.
Protocol& get_protocol();

}  // namespace strata::serve
