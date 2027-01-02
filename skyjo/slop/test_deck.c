// Checks that a new game has the whole deck. A pointer cast once corrupted the draw pile, but only at -O2 and -Os, and
// only in a program as small as this one. Keep it separate from the other tests.

#include "test.h"

int
main(void)
{
    skyjo_game_t game;
    CHECK(skyjo_game_new(&game, 2) == SKYJO_OK, "new");
    int count = 0;
    for (int i = 0; i < SKYJO_CARD_VALUE_MAX; ++i) count += game.draw_pile.card_value_counts[i];
    CHECK(count == 150, "the draw pile has %d cards", count);
    printf("the draw pile has %d cards\n", count);
    return 0;
}
