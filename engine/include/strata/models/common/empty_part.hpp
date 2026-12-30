// include/strata/models/common/empty_part.hpp - a conversation's part on a GPU that runs none of the model's layers but
// computes experts of another GPU's (PagedCard::lent).
#pragma once

#include "strata/common/serve/paged_model.hpp"

#include <string>

namespace strata::models {

/// A conversation's part on a GPU that runs no layers: an empty region, as the pool knows a conversation by its
/// regions.
struct EmptyPart final : serve::PagedPart {
    core::PagePool* pool = nullptr;
    core::ConversationId conversation = 0;

    static core::StateLayout get_layout() {
        core::StateLayout layout;
        layout.add(core::RegionKind::fixed, 1, 1, 1, "Nothing");
        return layout;
    }
    /// Gets the regions of its copy in the RAM's pool: none.
    static core::RegionSpan get_span() {
        core::RegionSpan span;
        span.count = 0;
        return span;
    }
    bool is_ready() const override { return pool != nullptr; }
    bool init(core::PagePool& p, core::ConversationId id, std::string& err) override {
        if (const std::string why = p.grow_conversation(id, 0); !why.empty()) {
            err = "the page pool: " + why;
            return false;
        }
        pool = &p;
        conversation = id;
        return true;
    }
    bool reserve(int64_t, std::string&) override { return true; }
    bool can_reserve_without_growth(int64_t) const override { return true; }
    void truncate(int64_t) override {}
    void release() override {
        if (pool)
            pool->remove_conversation(conversation);
        pool = nullptr;
    }
    bool refresh(std::string&) override { return true; }
    void clear_state() override {}
    void set_layers(int64_t, int64_t) override {}
    uint64_t bytes() const override { return pool ? pool->page_bytes() : 0; }
    core::ConversationId id() const override { return conversation; }
    int64_t get_pool_tokens(int64_t tokens) const override { return tokens; }
};

}  // namespace strata::models
