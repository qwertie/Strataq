// Image identity key for parked and paged conversations: token equality and image identity are both required for reuse.
#pragma once

#include <cstdint>

namespace strata::core {

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

}  // namespace strata::core
