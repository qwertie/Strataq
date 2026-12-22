// include/strata/base/gpu/stream_pacer.hpp - keeps the host from queueing work far ahead of the GPU.
//
// Queueing a layer takes the host a millisecond, running it can take the GPU a hundred.  Without a brake, the host
// queues all of a prompt chunk and then waits for seconds, in which it can neither tell how far the GPU is nor stop it.
#pragma once

#include "strata/base/gpu/runtime_calls.hpp"

#include <array>
#include <cstdint>

namespace strata::gpu {

/// Marks steps of a stream's work, and holds the host back while the GPU is more than kAhead steps behind: enough that
/// the GPU never waits for the host.  Used by one thread, with the stream's device current.
class StreamPacer {
public:
    static constexpr int64_t kAhead = 2;

    StreamPacer() = default;
    StreamPacer(const StreamPacer&) = delete;
    StreamPacer& operator=(const StreamPacer&) = delete;
    ~StreamPacer() {
        for (const cudaEvent_t event : events_)
            if (event)
                (void) destroy_event(event);
    }

    /// Forgets the steps marked so far.
    void restart() { marked_ = 0; }
    /// Marks the end of the step queued last on `stream` and waits until at most kAhead steps are unfinished; gets how
    /// many have finished since restart().  A runtime failure counts as finished: the stream's next check reports it.
    int64_t finish_step(cudaStream_t stream) {
        cudaEvent_t& event = events_[(size_t) (marked_++ % (int64_t) events_.size())];
        if (event == nullptr && create_event(&event) != cudaSuccess)
            event = nullptr;
        if (event != nullptr)
            (void) record_event(event, stream);
        if (marked_ <= kAhead)
            return 0;
        // (the oldest of the ring's events: the step kAhead before the one just marked)
        if (const cudaEvent_t oldest = events_[(size_t) (marked_ % (int64_t) events_.size())]; oldest != nullptr)
            (void) synchronize_event(oldest);
        return marked_ - kAhead;
    }

private:
    std::array<cudaEvent_t, kAhead + 1> events_{};
    int64_t marked_ = 0;
};

}  // namespace strata::gpu
