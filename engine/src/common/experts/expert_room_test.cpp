// The GPU pools' room that the expert skips claim (ExpertRoom): no GPU, no model.
#include <cstdio>
#include <thread>
#include <vector>

#include "strata/common/experts/expert_room.hpp"

using strata::core::ExpertKey;
using strata::core::ExpertRoom;

static int failed = 0;
#define CHECK(x) \
    do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    {   // two layers of 2-page experts share pool 0, which has 5 pages: two claims fit, a third does not
        ExpertRoom room(3, 8, 2);
        CHECK(!room.try_claim(0, 1));   // no room yet
        room.set_layer(0, 0, 2);
        room.set_layer(1, 0, 2);
        room.set_pool_room(0, 5);
        CHECK(room.try_claim(0, 1));
        CHECK(room.try_claim(0, 1));    // the same expert again: kept, no more room taken
        CHECK(room.try_claim(1, 3));
        CHECK(!room.try_claim(1, 4));
        CHECK(room.try_claim(0, 1));    // a claimed expert stays kept once the room has run out
        CHECK(!room.try_claim(2, 0));   // layer 2 has no room
        CHECK(!room.try_claim(0, 8) && !room.try_claim(3, 0) && !room.try_claim(-1, 0));   // outside the model
        const std::vector<ExpertKey> claims = room.take_claims();
        CHECK(claims.size() == 2 && claims[0].layer == 0 && claims[0].expert == 1 && claims[1].layer == 1 &&
              claims[1].expert == 3);
        CHECK(room.take_claims().empty());
        CHECK(!room.try_claim(0, 1));   // taken: a claim again needs room
    }
    {   // pools apart: layer 1's pool 1 has room when pool 0 has none; a refused expert is never claimed
        ExpertRoom room(2, 8, 2);
        room.set_layer(0, 0, 1);
        room.set_layer(1, 1, 1);
        room.set_pool_room(1, 4);
        CHECK(!room.try_claim(0, 0));
        room.refuse({1, 5});
        CHECK(!room.try_claim(1, 5));
        CHECK(room.try_claim(1, 6));
        room.set_layer(1, 1, 0);        // its pool has no place for one now
        CHECK(!room.try_claim(1, 7));
    }
    {   // threads claiming at once take no more than the room
        ExpertRoom room(1, 1000, 1);
        room.set_layer(0, 0, 1);
        room.set_pool_room(0, 100);
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t)
            threads.emplace_back([&room, t] {
                for (int e = t * 250; e < (t + 1) * 250; ++e)
                    (void) room.try_claim(0, e);
            });
        for (std::thread& t : threads)
            t.join();
        CHECK(room.take_claims().size() == 100);
    }
    if (failed == 0)
        std::printf("expert_room_test: ok\n");
    return failed == 0 ? 0 : 1;
}
