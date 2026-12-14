#include "strata/models/onnx/engine.hpp"

#include "strata/common/serve/loop.hpp"
#include "strata/common/serve/request.hpp"
#include "strata/common/serve/request_output.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>

namespace strata::onnx {
namespace {
using namespace serve;
using Clock = std::chrono::steady_clock;
constexpr int vocab = 32768;

struct Options {
    std::string model;
    int context = 8192;
};

// Falcon-H1 exports one row of scores, attention keys and values, convolution and recurrent state.
// Keep the mapping in graph order once checked. Only the state values themselves belong to a request.
class Decoder {
public:
    explicit Decoder(const Options& options);
    std::span<const float> step(std::span<int64_t> ids, int64_t total, std::vector<Ort::Value>& state);

private:
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "strata-onnx"};
    Ort::Session session{nullptr};
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<std::string> inputs, outputs;
    std::vector<const char*> input_names, output_names;
    std::vector<std::vector<int64_t>> initial_shapes;
};

Options parse_options(int argc, char** argv);
struct Conversation {
    std::vector<Ort::Value> state;
    void generate(Decoder& decoder, Input& input, Loop& loop, const RequestLine& request, int context);
    MemoryReport describe_memory(int context) const;
};
int sample_token(std::span<const float> logits, const std::vector<int64_t>& history, const Sampling& s,
                 std::mt19937_64& rng);
}  // namespace

int run_engine(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::puts("  --model FILE  Falcon-H1 Tiny 90M ONNX decoder\n"
                  "  --max-context N  Prompt and answer token limit (default 8192)");
        return 0;
    }
    const Options options = parse_options(argc, argv);
    Decoder decoder(options);
    Input input(true);
    Conversation conversation;
    EngineHooks hooks;
    hooks.describe_memory = [&] { return conversation.describe_memory(options.context); };
    hooks.list_conversations = [] { return std::vector<core::HeldConversation>{}; };
    Loop loop(input, hooks);
    std::printf("INFO request_capacity=1 provider=cpu\nREADY %d stop requests memory\n", options.context);
    std::fflush(stdout);
    std::string line;
    while (loop.next(line) && line != "QUIT") {
        RequestLine request;
        if (!parse_request_line(line, request) || request.request_id.empty()) {
            print_response("ERR unsupported ONNX command, expected a text RUN request\n");
            continue;
        }
        const RequestOutput output(request.request_id);
        try {
            conversation.generate(decoder, input, loop, request, options.context);
        } catch (const std::exception& error) {
            std::string message = error.what();
            std::replace_if(message.begin(), message.end(), [](char c) { return c == '\r' || c == '\n'; }, ' ');
            print_response("ERR %s\n", message.c_str());
        }
        conversation.state.clear();
        input.finish_request(request.request_id);
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
}

namespace {
Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--serve")
            continue;
        if (++i >= argc)
            throw std::invalid_argument("missing value for " + arg);
        std::string value = argv[i];
        if (arg == "--model")
            options.model = value;
        else if (arg == "--max-context") {
            size_t end;
            options.context = std::stoi(value, &end);
            if (end != value.size() || options.context < 1 || options.context > 262144)
                throw std::invalid_argument("expected --max-context 1..262144");
        } else
            throw std::invalid_argument("unknown ONNX option " + arg);
    }
    if (options.model.empty())
        throw std::invalid_argument("expected --model FILE.onnx [--max-context N]");
    return options;
}

void Conversation::generate(Decoder& decoder, Input& input, Loop& loop, const RequestLine& request, int context) {
    if (request.pictures)
        throw std::invalid_argument("Falcon-H1 Tiny accepts text only");
    std::vector<int64_t> history;
    std::string error;
    if (!parse_i64_list(request.ids.c_str(), history, error))
        throw std::invalid_argument(error);
    if (std::ranges::any_of(history, [](int64_t id) { return id < 0 || id >= vocab; }))
        throw std::invalid_argument("token outside Falcon's vocabulary");
    const auto prompt = int64_t(history.size());
    if (request.max_new < 1 || request.max_new > context - prompt)
        throw std::invalid_argument("invalid output limit or request exceeds context");
    Sampling sampling;
    LogprobRequest lp;
    for (const auto& [key, value] : request.keys) {
        if (!read_sampling_key(key, value, sampling) && !read_logprob_key(key, value, lp))
            throw std::invalid_argument("unsupported ONNX request option " + key);
    }
    if (!std::isfinite(sampling.temperature) || sampling.temperature < 0 || !(sampling.penalty_repeat > 0))
        throw std::invalid_argument("invalid temperature or repetition penalty");
    std::mt19937_64 rng(sampling.seed ? sampling.seed : std::random_device{}());
    print_response("STARTED\n");
    using Milliseconds = std::chrono::duration<double, std::milli>;
    const auto start = Clock::now();
    auto decoded = start;
    const char* finish = "length";
    int produced = 0;
    while (produced < request.max_new) {
        loop.poll_inspections();
        if (input.is_stop_requested()) {
            finish = "cancel";
            break;
        }
        auto ids = std::span(history).last(produced ? 1 : history.size());
        const auto logits = decoder.step(ids, int64_t(history.size()), state);
        if (!produced) {
            decoded = Clock::now();
            const double ms = Milliseconds(decoded - start).count();
            print_response("PP %lld %lld %.3f %.3f\n", (long long)prompt, (long long)prompt, ms,
                           ms > 0 ? 1000.0 * prompt / ms : 0.0);
        }
        const int token = sample_token(logits, history, sampling, rng);
        history.push_back(token);
        ++produced;
        print_response("T %d\n", token);
        if (lp.top >= 0 || !lp.allowed.empty())
            print_response("%s", format_logprob_line(logits.data(), logits.size(), token, lp).c_str());
        if (token == 228 || token == 11) {  // Falcon-H1 Tiny's generation_config.json
            finish = "stop";
            break;
        }
    }
    print_response("DONE %d %lld %.3f %.3f %s\n", produced, (long long)prompt,
                   Milliseconds(decoded - start).count(), Milliseconds(Clock::now() - decoded).count(), finish);
}

// Report only the cache tensors we hold. ORT owns the weights and its work buffers.
MemoryReport Conversation::describe_memory(int context) const {
    MemoryReport report;
    auto& ram = report.at("ram");
    for (size_t i = 1; i < state.size(); ++i)
        ram.add("conversations", state[i].GetTensorSizeInBytes());
    report.add_settings({{"context_capacity", context}});
    return report;
}

Decoder::Decoder(const Options& options) {
    session = Ort::Session(env, std::filesystem::u8path(options.model).c_str(), Ort::SessionOptions{});
    inputs = session.GetInputNames();
    outputs = session.GetOutputNames();
    if (inputs.size() != 3 + 24 * 4 || outputs.size() != 1 + 24 * 4 || inputs[0] != "input_ids" ||
        inputs[1] != "attention_mask" || inputs[2] != "num_logits_to_keep" || outputs[0] != "logits")
        throw std::invalid_argument("expected the Falcon-H1 Tiny 90M ONNX decoder (see docs/ONNX.md)");
    for (const auto& name : inputs)
        input_names.push_back(name.c_str());
    for (const auto& name : outputs)
        output_names.push_back(name.c_str());
    // Three prompt inputs precede the cache. One output (logits) precedes its replacement.
    for (size_t i = 3; i < inputs.size(); ++i) {
        const auto type = session.GetInputTypeInfo(i);
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        auto shape = tensor.GetShape();
        const bool attention = inputs[i].starts_with("past_key_values.");
        const std::string_view prefix = attention ? "past_key_values" : "past";
        if ((!attention && !inputs[i].starts_with("past_conv.") && !inputs[i].starts_with("past_ssm.")) ||
            outputs[i - 2] != "present" + inputs[i].substr(prefix.size()) || shape.size() < 3 ||
            tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::invalid_argument("expected Falcon-H1 float32 state for " + inputs[i] + " (use model_q4.onnx)");
        shape[0] = 1;
        if (attention)
            shape[2] = 0;
        initial_shapes.push_back(std::move(shape));
    }
}

// The first call reads the prompt. Later calls move the previous Run's state into the input list without
// copying the tensors. The returned logits live in state[0] until the next call or the end of the request.
std::span<const float> Decoder::step(std::span<int64_t> ids, int64_t total, std::vector<Ort::Value>& state) {
    const auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> mask(total, 1);
    int64_t keep = 1;
    const int64_t id_shape[] = {1, int64_t(ids.size())}, mask_shape[] = {1, total};
    std::vector<Ort::Value> feed;
    feed.reserve(inputs.size());
    feed.push_back(Ort::Value::CreateTensor(cpu, ids.data(), ids.size(), id_shape, 2));
    feed.push_back(Ort::Value::CreateTensor(cpu, mask.data(), mask.size(), mask_shape, 2));
    feed.push_back(Ort::Value::CreateTensor(cpu, &keep, 1, nullptr, 0));
    if (state.empty()) {
        for (const auto& shape : initial_shapes) {
            auto value = Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());
            const size_t count = value.GetTensorTypeAndShapeInfo().GetElementCount();
            if (count)
                std::fill_n(value.GetTensorMutableData<float>(), count, 0.f);
            feed.push_back(std::move(value));
        }
    } else {
        for (size_t i = 1; i < state.size(); ++i)
            feed.push_back(std::move(state[i]));
    }
    state = session.Run(Ort::RunOptions{}, input_names.data(), feed.data(), feed.size(),
                        output_names.data(), outputs.size());
    const auto scores = state.front().GetTensorTypeAndShapeInfo();
    if (scores.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || scores.GetElementCount() != vocab)
        throw std::runtime_error("expected one row of 32768 float32 logits");
    return {state.front().GetTensorData<float>(), scores.GetElementCount()};
}

// The native sampler runs on the GPU. Follow its order on the host for ORT's row of scores.
int sample_token(std::span<const float> logits, const std::vector<int64_t>& history, const Sampling& s,
                 std::mt19937_64& rng) {
    std::vector<float> scores(logits.begin(), logits.end());
    if (s.penalty_last_n > 0) {
        std::map<int64_t, int> counts;
        for (auto id : std::span(history).last(std::min(history.size(), size_t(s.penalty_last_n))))
            ++counts[id];
        for (auto [id, n] : counts) {
            float& x = scores[id];
            x = x > 0 ? x / s.penalty_repeat : x * s.penalty_repeat;
            x -= n * s.penalty_freq + s.penalty_present;
        }
    }
    if (!std::ranges::all_of(scores, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("nonfinite Falcon scores");
    if (s.temperature <= 0)
        return int(std::ranges::max_element(scores) - scores.begin());
    std::vector<int> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    const int k = s.top_k > 0 ? std::min(s.top_k, 64) : 64;
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    const double best = scores[ids[0]];
    std::vector<double> weights(k);
    for (int i = 0; i < k; ++i)
        weights[i] = std::exp(scores[ids[i]] - best);
    double left = s.top_p * std::accumulate(weights.begin(), weights.end(), 0.);
    int n = 0;
    while (n < k && (n == 0 || (left > 0 && weights[n] >= s.min_p))) {
        left -= weights[n];
        weights[n] = std::exp((scores[ids[n]] - best) / s.temperature);
        ++n;
    }
    return ids[std::discrete_distribution<int>(weights.begin(), weights.begin() + n)(rng)];
}
}  // namespace
}  // namespace strata::onnx
