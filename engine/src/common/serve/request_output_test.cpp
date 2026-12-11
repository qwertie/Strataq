// The engine's untagged STATUS lines (say_status in request_output.hpp): their framing and their rate limit.
#include "strata/common/serve/request_output.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::serve;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}
}  // namespace

int main() {
    const std::filesystem::path file = std::filesystem::temp_directory_path() / "strata_request_output_test.txt";
    if (std::freopen(file.string().c_str(), "w", stdout) == nullptr) {
        std::fprintf(stderr, "FAIL: cannot write %s\n", file.string().c_str());
        return 1;
    }
    say_status("Reading the model's weights");
    say_status("Loading the experts: 1%", true);   // (skipped: a quarter second has not passed)
    {
        const RequestOutput output("r1");   // (a status belongs to no request)
        print_response("T ");
        say_status("Loading the experts: 2%");
        print_response("42\n");
    }
    say_status("");
    std::vector<std::thread> writers;
    for (int i = 0; i < 8; ++i)
        writers.emplace_back([] { say_status("From a worker"); });
    for (auto& writer : writers)
        writer.join();
    std::fflush(stdout);
    std::ostringstream text;
    text << std::ifstream(file).rdbuf();
    std::string expected = "STATUS Reading the model's weights\nSTATUS Loading the experts: 2%\nR r1 T 42\nSTATUS\n";
    for (int i = 0; i < 8; ++i)
        expected += "STATUS From a worker\n";
    check(text.str() == expected,
          "status lines are untagged, an empty one ends the status, and a progress line comes at most every 250 ms");
    std::fprintf(stderr, "request_output_test: %d checks passed\n", checks);
    std::fclose(stdout);
    std::filesystem::remove(file);
    return 0;
}
