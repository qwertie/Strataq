// include/strata/models/common/cpu_lane.hpp - the CPU-expert service of the paged engines (Qwen3.8 and DeepSeek V4.1).
//
// A layer's routed experts are computed partly on the GPU (those its expert pages hold) and partly on the CPU.  The
// GPU decides which, from its own residency table, and publishes each layer's routing, its decision per entry and the
// expert inputs as a request in mapped host memory (LaneMailbox); it computes its own experts without waiting.  The
// service's thread has the engine compute the CPU's experts (its formats and its expert store), sums their rows,
// weighted, for each token on the host, and answers; the GPU waits for the answer only where it adds a token's sum
// to its own (DeepSeek in its experts' combine, Qwen3.8 after it: lane_wait_add).
//
// Other GPUs, the helpers, may answer the same requests beside the host, with the experts that they hold (Qwen3.8's
// LentWindow): each reads the request from the same memory and writes a sum of its own (lane_take, lane_help).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace strata::models {

/// One request and its answer, as host or as device addresses of the same mapped memory.  Entry i = t * k + j is
/// token t's j-th routed expert, k the request's experts a token (at most the mailbox's).
struct LaneSlot {
    // the GPU's request (`seq` written last)
    uint32_t* seq = nullptr;       ///< the request's number; 0 while the slot holds none
    int32_t* head = nullptr;       ///< [0] tokens, [1] experts a token (k), [2] the layer, [3] a tag of the engine's
    int32_t* ids = nullptr;        ///< entry i's expert (outside [0, experts): no expert)
    int32_t* uids = nullptr;       ///< entry i's expert as the router itself chose it, before a route prior
    float* w = nullptr;            ///< entry i's routing weight
    int32_t* gpu = nullptr;        ///< 1 where the GPU computes entry i itself
    float* x = nullptr;            ///< token t's expert input, `dim` floats at t * dim
    // the host's answer
    uint32_t* done_seq = nullptr;  ///< the request's number once `has` and `sum` are complete
    int32_t* has = nullptr;        ///< 1 where token t took an expert the CPU computed, else 0
    float* sum = nullptr;          ///< token t's CPU experts' rows weighted and added up, `dim` floats at t * dim
    float* rows = nullptr;         ///< LaneMailbox::init's `row_space`: room for the engine's rows (LaneRequest)
    // the helpers' part
    int helpers = 0;               ///< the helper GPUs, which answer every request
    uint32_t* asked = nullptr;     ///< the request's number again, which the host does not clear as it does `seq`
    uint32_t* helped = nullptr;    ///< the request's number once helper h's answer is complete, at h * kHelpedStride
    int32_t* helper_has = nullptr; ///< as `has`, helper h's at h * most_tokens
    float* helper_sum = nullptr;   ///< as `sum`, helper h's at h * most_tokens * dim
    uint8_t* x_q8 = nullptr;       ///< token t's expert input as q8_1 blocks (get_q8_row_bytes), for the helpers
    int most_tokens = 0;           ///< the tokens a request has room for

    static constexpr int kHelpedStride = 16;   ///< (a cache line each)
    /// Gets the bytes of a row of `dim` values, a multiple of 256, as q8_1 blocks: less than a third of its floats'.
    static constexpr size_t get_q8_row_bytes(int dim) { return (size_t) dim / 32 * 36; }
};

/// The mapped memory of one GPU's requests: `slots` slots, request `seq` in slot seq % slots.  The GPU must not
/// publish into a slot whose request the host has not answered yet: `slots` exceeds the requests that can be in
/// flight at once.
class LaneMailbox {
public:
    LaneMailbox() = default;
    ~LaneMailbox();
    LaneMailbox(const LaneMailbox&) = delete;
    LaneMailbox& operator=(const LaneMailbox&) = delete;
    /// Allocates the mapped memory on the current device for requests of up to `rows` tokens of `k` experts of `dim`
    /// floats; `row_space`: with room in each slot for the engine to write the CPU's rows into (mapped, so another
    /// GPU can write there too), else the engine keeps its rows itself.  `helpers`: the GPUs that answer every request
    /// beside the host.
    bool init(int slots, int rows, int k, int dim, bool row_space, std::string& err, int helpers = 0);
    bool ready() const { return base_ != nullptr; }
    LaneSlot host(uint32_t seq) const { return view(base_, seq); }
    LaneSlot device(uint32_t seq) const { return view(dev_, seq); }
    /// Clears every slot's numbers (the requests' numbers start again, as Qwen3.8's do at each window).  Only while
    /// no request is in flight.
    void reset();
    /// Raises every slot's answer number past any request to unblock the GPU when the engine gives up a window, and
    /// keeps it there (an answer the service finishes afterwards raises it again) until reset().
    void release();
    bool released() const { return released_.load(std::memory_order_acquire); }
    int dim() const { return dim_; }

private:
    LaneSlot view(uint8_t* base, uint32_t seq) const;
    uint8_t* base_ = nullptr;
    uint8_t* dev_ = nullptr;
    int slots_ = 0, rows_ = 0, dim_ = 0, helpers_ = 0;
    size_t slot_bytes_ = 0;
    std::atomic<bool> released_{false};   ///< release() was called since the last reset()
    size_t off_[12] = {};   ///< offsets of the arrays in a slot after the cache lines of its two numbers
};

/// One request as the engine sees it when it computes the CPU's share.
struct LaneRequest {
    int box = 0;                   ///< the mailbox's index in the lane
    uint32_t seq = 0;
    int layer = 0, tag = 0, tokens = 0, k = 0, dim = 0;
    const int32_t* ids = nullptr;
    const int32_t* uids = nullptr; ///< the router's own choice per entry (LaneSlot::uids), which the use counts take
    const float* w = nullptr;
    const int32_t* gpu = nullptr;  ///< the GPU's decision per entry (1: it computes the entry itself)
    const float* x = nullptr;
    float* rows = nullptr;         ///< the slot's room for the engine's rows (row r at r * dim), or null
};

/// The rows the engine computed for a request (`dim` floats each), each listed with its token and weight, in the order
/// they are added up.
class LaneAnswer {
public:
    void add(int token, const float* row, float weight) { items_.push_back({token, row, weight}); }
    struct Item {
        int token;
        const float* row;
        float weight;
    };
    const std::vector<Item>& items() const { return items_; }
    void clear() { items_.clear(); }

private:
    std::vector<Item> items_;
};

/// The service: a thread of its own answers the requests of its mailboxes, each in the order of its numbers.
class CpuExpertLane {
public:
    /// Computes the CPU's share of a request and lists its rows.
    using ServeFn = std::function<void(const LaneRequest& req, LaneAnswer& answer)>;
    CpuExpertLane() = default;
    ~CpuExpertLane();
    CpuExpertLane(const CpuExpertLane&) = delete;
    CpuExpertLane& operator=(const CpuExpertLane&) = delete;

    /// Adds a mailbox whose first request is number 1; gets its index.  Before start().
    int add(LaneMailbox* box);
    /// Starts answering on the service's thread, which runs only on the logical CPUs `cpus` if any are given
    /// (platform::pin_self); with none it keeps the affinity the OS gives a new thread.  `device` (-1: none) is made
    /// the thread's current GPU first: on a thread without one, each cudaGetDevice (as in OnDevice) takes ~4 us
    /// (CUDA 13, Linux).
    void start(ServeFn serve, std::vector<int> cpus = {}, int device = -1);
    /// Stops the service's thread.
    void stop();
    /// Makes mailbox `box` answer request 1 next and clears its slots (LaneMailbox::reset); only while no request
    /// of it is in flight.
    void restart(int box);
    /// Gets how many requests of mailbox `box` it has answered since it (re)started.
    uint32_t served(int box) const { return boxes_[(size_t) box]->next.load(std::memory_order_acquire) - 1; }
    bool answered(int box, uint32_t seq) const { return served(box) >= seq; }

private:
    struct Box {
        LaneMailbox* mail = nullptr;
        std::atomic<uint32_t> next{1};   ///< the next request number to answer
    };
    /// Answers the next request of `b` if it has arrived; gets whether it did.
    bool try_serve(int b);
    void run_thread();

    ServeFn serve_;
    std::vector<std::unique_ptr<Box>> boxes_;
    LaneAnswer answer_;
    std::thread thread_;
    std::atomic<bool> quit_{false};
};

}  // namespace strata::models
