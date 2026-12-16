#include "strata/common/serve/request_output.hpp"
#include "strata/common/serve/request.hpp"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace strata::serve {
namespace {
// Model callbacks do not accept a transport parameter; this scope is confined to their invoking thread.
thread_local std::string request_id, command_id;
std::mutex output_mutex;
thread_local std::string pending;

void emit_line(const std::string& line);
}

RequestOutput::RequestOutput(const std::string& id) : previous_(request_id) { request_id = id; }
RequestOutput::~RequestOutput() { request_id = previous_; }
InspectionOutput::InspectionOutput() : request_(std::move(request_id)), command_(std::move(command_id)) {
    request_id.clear();
    command_id.clear();
}
InspectionOutput::~InspectionOutput() {
    request_id = std::move(request_);
    command_id = std::move(command_);
}
const std::string& get_output_request() { return request_id; }

void clear_output_request() { request_id.clear(); command_id.clear(); }

bool translate_protocol_command(std::string& line) {
    if (line.rfind("ASK ", 0) == 0) {
        const size_t end = line.find(' ', 4);
        const std::string id = line.substr(4, end == std::string::npos ? end : end - 4);
        if (end == std::string::npos || !is_protocol_identity(id)) {
            print_response("ERR malformed ASK command\n");
            return false;
        }
        command_id = id;
        line.erase(0, end + 1);
        if (line.rfind("RUN ", 0) == 0 || line.rfind("RUNI ", 0) == 0) {
            print_response("ERR generation uses RUN directly\n");
            return false;
        }
    }
    return true;
}

int print_response(const char* format, ...) {
    va_list args, copy;
    va_start(args, format);
    va_copy(copy, args);
    const int n = std::vsnprintf(nullptr, 0, format, copy);
    va_end(copy);
    if (n < 0) {
        va_end(args);
        return n;
    }
    std::vector<char> bytes((size_t) n + 1);
    std::vsnprintf(bytes.data(), bytes.size(), format, args);
    va_end(args);
    pending.append(bytes.data(), (size_t) n);
    for (size_t end; (end = pending.find('\n')) != std::string::npos;) {
        const std::string line = pending.substr(0, end);
        pending.erase(0, end + 1);
        emit_line(line);
    }
    return n;
}

void say_status(const std::string& text, bool is_progress) {
    using Clock = std::chrono::steady_clock;
    static std::mutex status_mutex;
    static std::optional<Clock::time_point> last;
    std::lock_guard<std::mutex> lock(status_mutex);
    const Clock::time_point now = Clock::now();
    if (is_progress && last && now - *last < std::chrono::milliseconds(250))
        return;
    last = now;
    // Status is a complete line; leave any request fragments in this thread's buffer untouched.
    emit_line(text.empty() ? "STATUS" : "STATUS " + text);
}

namespace {
void emit_line(const std::string& line) {
    std::string id = request_id;
    const bool telemetry =
        line.rfind("BSTAT", 0) == 0 || line.rfind("PSTAT", 0) == 0 || line.rfind("STATUS", 0) == 0;
    if (telemetry)   // the server reads them apart from any request (a step may run inside a prompt read's scope)
        id.clear();
    std::lock_guard<std::mutex> lock(output_mutex);
    // Keep protocol failures visible in stderr too; stdout framing stays unchanged for clients.
    if (line.starts_with("ERR ") || line.starts_with("SERR "))
        std::fprintf(stderr, "error: %s\n", line.c_str());
    if (!id.empty())
        std::printf("R %s ", id.c_str());
    else if (!telemetry && !command_id.empty())
        std::printf("C %s ", command_id.c_str());
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}
}

}  // namespace strata::serve
