// src/common/serve/memory_report.cpp - see memory_report.hpp.
#include "strata/common/serve/memory_report.hpp"

#include <charconv>
#include <string_view>

namespace strata::serve {

namespace {
/// Makes an object of name-value pairs; text that is a whole number becomes one.
template <class Pairs>
Json make_object(const Pairs& pairs);
Json format_memory(const Memory& m);
Json format_block(const core::MemoryBlock& b);
/// Gets a figure that is only worth saying when it is not zero.
std::optional<uint64_t> get_if_any(uint64_t value) { return value ? std::optional(value) : std::nullopt; }
}  // namespace

Json format_memory_report(MemoryReport report) {
    Json conversations = Json::array();
    for (const HeldConversation& c : report.conversations) {
        if (std::string_view(c.state) == "parked") {
            Memory& m = report.at(std::string_view(c.place) == "disk" ? "ssd" : "ram");
            if (!m.pool_pages)   // (a pool's own blocks count the conversations it holds)
                m.add_blocks({{{"paused", "Paused conversations", c.id}, c.bytes}});
            ++m.paused_count;
        }
        conversations.add(Json::object().add("id", c.id).add("place", c.place).add("state", c.state)
            .add("count", c.count).add("capacity", c.capacity).add("bytes", c.bytes)
            .add("lastTokensAt", get_if_any(c.last_tokens_at)));
    }
    Json memories = Json::array();
    for (const Memory& m : report.memories)
        memories.add(format_memory(m));
    Json out = Json::object().add("memories", memories).add("settings", make_object(report.settings))
        .add("details", make_object(report.details)).add("conversations", conversations)
        .add("expertFill", Json::object().add("loaded", report.experts_loaded).add("pending", report.experts_pending))
        .add("pauseDirectory", report.pause_directory);
    if (!report.shortfall.empty())
        out.add("shortfall", report.shortfall);
    return out;
}

namespace {
template <class Pairs>
Json make_object(const Pairs& pairs) {
    Json out = Json::object();
    for (const auto& [name, value] : pairs)
        if constexpr (std::is_arithmetic_v<std::remove_cvref_t<decltype(value)>>)
            out.add(name, value);
        else {
            int64_t number = 0;
            const char* const end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, number);
            if (!value.empty() && parsed.ec == std::errc{} && parsed.ptr == end)
                out.add(name, number);
            else
                out.add(name, value);
        }
    return out;
}

Json format_memory(const Memory& m) {
    Json out = Json::object().add("id", m.id).add("unified", m.unified);
    if (!m.name.empty())
        out.add("name", m.name);
    if (m.total > 0)
        out.add("total", m.total).add("free", m.free).add("shared", get_if_any(m.shared));
    if (m.setting > 0)
        out.add("setting", m.setting).add("settingWeights", get_if_any(m.setting_weights)).add("smallest", m.smallest)
            .add("largest", m.largest).add("poolOffset", m.pool_offset);
    if (m.paused_count > 0 || m.paused_budget > 0)
        out.add("pausedCount", m.paused_count).add("pausedBudget", get_if_any(m.paused_budget));
    Json extra = Json::object();
    if (m.pool_pages > 0)
        extra.add("pool_pages", m.pool_pages).add("allocated_pages", m.allocated_pages)
            .add("fragmented_pages", m.fragmented_pages);
    extra.add("pool_shared", get_if_any(m.pool_shared)).add("dedicated_full", get_if_any(m.dedicated_full))
        .add("kept_free", get_if_any(m.kept_free)).add("mapped", get_if_any(m.mapped))
        .add("dedicated_room", m.dedicated_room).add("commit_room", m.commit_room);
    if (m.share)
        extra.add("in_share", m.share->mine).add("share_free", m.share->size - std::min(m.share->size, m.share->all))
            .add("borrowed", m.share->mine_elsewhere);
    Json blocks = Json::array();
    for (const core::MemoryBlock& b : m.blocks)
        blocks.add(format_block(b));
    out.add("extra", extra).add("uses", make_object(m.uses)).add("blocks", blocks);
    return m.traffic.empty() ? out : out.add("traffic", make_object(m.traffic));
}

Json format_block(const core::MemoryBlock& b) {
    Json out = Json::object().add("category", b.name.category).add("pool", b.name.pool).add("label", b.name.label)
        .add("bytes", b.bytes);
    if (!b.identity_group.empty() && !b.ids.empty())
        out.add("group", b.identity_group).add("ids", Json::make_array(b.ids));
    return out;
}
}  // namespace

}  // namespace strata::serve
