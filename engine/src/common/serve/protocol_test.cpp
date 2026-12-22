// The protocol's parts that need no process: JSON text and command lines (json.hpp, protocol.hpp). The threads are
// tested through protocol_driver (app/tests/engine.test.ts).
#include "strata/common/serve/protocol.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::serve;
using strata::Json;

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
    check(Json::object().text() == "{}" && Json::array().text() == "[]", "empty values");
    check(Json::object().add("a", 1).add("b", -2.5).add("c", true).add("d", "x").add("e", nullptr).text() ==
              R"({"a":1,"b":-2.5,"c":true,"d":"x","e":null})", "each kind of value");
    check(Json::array().add("a\"b\\c\n\x01" "é").text() == "[\"a\\\"b\\\\c\\u000a\\u0001é\"]",
          "quotes, backslashes and control characters are escaped, UTF-8 is not");
    check(Json::object().add("x", std::optional<int>()).add("y", std::optional<int>(3)).text() == R"({"y":3})",
          "an empty optional is left out");
    check(Json::array().add(std::nan("")).add(std::numeric_limits<double>::infinity()).text() == "[null,null]",
          "JSON has no non-finite numbers");
    check(Json::object().add("a", 1).add_all(Json::object()).add_all(Json::object().add("b", 2)).text() ==
              R"({"a":1,"b":2})", "objects merge");
    check(Json::object().add("r", Json::raw(R"({"a":[1]})"))
                  .add("s", Json::make_array(std::vector<int>{1, 2})).text() == R"({"r":{"a":[1]},"s":[1,2]})", "text written before, and lists");
    check(Json::array().add(uint64_t(1) << 53).text() == "[9007199254740992]", "large numbers keep their digits");

    Command c;
    check(parse_command("generate r1 max_new=5  tokens=1,2,3", c).empty() && c.name == "generate" && c.id == "r1" &&
              c.args.size() == 2 && *c.find("tokens") == "1,2,3" && c.find("top_k") == nullptr, "a command's words");
    check(parse_command("record_experts c on", c).empty() && c.args[0].first == "on" && c.args[0].second.empty(),
          "a word without a value");
    check(parse_command("set c gpu-mib=1=2", c).empty() && *c.find("gpu-mib") == "1=2", "the first = splits");
    check(parse_command("quit", c).empty() && c.id.empty(), "quit has no id");
    check(!parse_command("memory", c).empty() && !parse_command("memory a/b", c).empty() && c.id.empty(),
          "other commands need an id of safe characters");
    check(!parse_command("set c =4", c).empty() && c.id == "c", "an argument needs a name; the command is known");
    check(parse_command("memory c", c).empty() && c.is_query() &&
              parse_command("set c a=1", c).empty() && !c.is_query(), "queries change nothing");
    std::printf("protocol_test: %d checks passed\n", checks);
    return 0;
}
