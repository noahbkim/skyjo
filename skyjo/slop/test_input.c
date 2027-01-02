// Checks specific past bugs, limits on rules and players, and that rejected actions never change the game.

#include <string.h>

#include "test.h"

/// Get the index of a card in the default deck by its value.
#define CARD(value) ((uint8_t)((value) + 2))

static void
test_single_low_card_does_not_clear(void)
{
    // Hidden fingers are zeroed, and index 0 is also the -2 card.
    skyjo_game_t game;
    CHECK(skyjo_game_new(&game, 2) == SKYJO_OK, "new");
    CHECK(skyjo_game_reveal_discard(&game, CARD(5)) == SKYJO_OK, "discard");
    CHECK(skyjo_game_reveal_first_card(&game, 0, CARD(-2)) == SKYJO_OK, "reveal");
    CHECK(skyjo_hand_get_count_cleared(&game.rules, &game.players[0].hand) == 0, "a single -2 cleared its column");
    CHECK(skyjo_hand_get_count_revealed(&game.rules, &game.players[0].hand) == 1, "the -2 isn't revealed");
}

static void
test_cleared_column_is_discarded(void)
{
    // Taking a 9 to complete [9, 9, -1] leaves a 9 on top of two 9s and the -1.
    skyjo_game_t game;
    CHECK(skyjo_game_new(&game, 2) == SKYJO_OK, "new");
    CHECK(skyjo_game_reveal_discard(&game, CARD(9)) == SKYJO_OK, "discard");
    game.state = SKYJO_GAME_DRAW_OR_TAKE_DISCARD;
    game.players[0].hand.fingers[3] = skyjo_finger_revealed(CARD(9));
    game.players[0].hand.fingers[4] = skyjo_finger_revealed(CARD(9));
    game.players[0].hand.fingers[5] = skyjo_finger_revealed(CARD(-1));
    CHECK(skyjo_game_take_discard(&game) == SKYJO_OK, "take");
    CHECK(skyjo_game_replace_with_discard(&game, 5, 0) == SKYJO_OK, "replace");
    CHECK(skyjo_hand_get_count_cleared(&game.rules, &game.players[0].hand) == 3, "the column wasn't cleared");
    CHECK(game.discard_card_value_index == CARD(9), "top discard is %d", game.discard_card_value_index);
    CHECK(game.discard_pile.card_value_counts[CARD(9)] == 2, "wrong number of 9s");
    CHECK(game.discard_pile.card_value_counts[CARD(-1)] == 1, "wrong number of -1s");
}

static void
test_rules_limits(void)
{
    skyjo_game_t game;
    for (int rows = 0; rows <= UINT8_MAX; ++rows)
    {
        for (int columns = 0; columns <= UINT8_MAX; ++columns)
        {
            skyjo_rules_t rules = SKYJO_RULES;
            rules.hand_row_count = (uint8_t)rows;
            rules.hand_column_count = (uint8_t)columns;
            bool is_valid = rows >= 3 && columns >= 1 && rows * columns <= SKYJO_FINGER_MAX;
            CHECK((skyjo_game_new_with(&game, rules, 2) == SKYJO_OK) == is_valid, "%dx%d hands", rows, columns);
        }
    }

    skyjo_rules_t rules = SKYJO_RULES;
    rules.card_value_count = SKYJO_CARD_VALUE_MAX + 1;
    CHECK(skyjo_game_new_with(&game, rules, 2) != SKYJO_OK, "accepted too many card values");

    for (int players = 0; players <= UINT8_MAX; ++players)
    {
        bool is_valid = players >= 2 && players <= SKYJO_PLAYER_MAX;
        CHECK((skyjo_game_new(&game, (uint8_t)players) == SKYJO_OK) == is_valid, "%d players", players);
    }

    // Two players need 2 * 12 + 3 cards.
    rules = SKYJO_RULES;
    memset(rules.card_value_counts, 0, sizeof(rules.card_value_counts));
    rules.card_value_counts[0] = 27;
    CHECK(skyjo_game_new_with(&game, rules, 2) == SKYJO_OK, "rejected the smallest deck");
    rules.card_value_counts[0] = 26;
    CHECK(skyjo_game_new_with(&game, rules, 2) != SKYJO_OK, "accepted a deck that's too small");
}

static void
test_pile_bounds(void)
{
    skyjo_pile_t pile = skyjo_pile_new(&SKYJO_RULES);
    uint8_t count = SKYJO_RULES.card_value_count;
    CHECK(skyjo_pile_draw(&SKYJO_RULES, &pile, count) == SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS, "draw");
    CHECK(skyjo_pile_discard(&SKYJO_RULES, &pile, count) == SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS, "discard");
    CHECK(skyjo_pile_discard(&SKYJO_RULES, &pile, 0) == SKYJO_ERROR_TOO_MANY_CARDS, "discard to a full pile");
}

/// Count every card in the game, wherever it is.
static int
count_cards(const skyjo_game_t *game)
{
    int count = skyjo_pile_get_count(&game->rules, &game->draw_pile);
    count += skyjo_pile_get_count(&game->rules, &game->discard_pile);
    count += skyjo_pile_get_count(&game->rules, &game->hidden_pile);
    count += game->state != SKYJO_GAME_REVEAL_DISCARD;
    count += game->state == SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;
    for (int p = 0; p < game->player_count; ++p)
    {
        count += skyjo_hand_get_count_revealed(&game->rules, &game->players[p].hand);
    }
    return count;
}

static void
test_random_actions(void)
{
    long accepted = 0, rejected = 0, rounds = 0;
    for (int seed = 0; seed < 2000; ++seed)
    {
        random_seed((uint64_t)seed);
        skyjo_game_t game;
        CHECK(skyjo_game_new(&game, (uint8_t)(2 + seed % (SKYJO_PLAYER_MAX - 1))) == SKYJO_OK, "seed %d", seed);
        for (int i = 0; i < 3000; ++i)
        {
            // Includes a few indices that are out of bounds.
            uint8_t finger = (uint8_t)random_below(14);
            uint8_t card = (uint8_t)random_below(17);
            int action = random_below(10);
            skyjo_game_t before = game;
            skyjo_result_t error = SKYJO_OK;
            switch (action)
            {
            case 0: error = skyjo_game_reveal_discard(&game, card); break;
            case 1: error = skyjo_game_reveal_first_card(&game, finger, card); break;
            case 2: error = skyjo_game_reveal_second_card(&game, finger, card); break;
            case 3: error = skyjo_game_draw_card(&game, card); break;
            case 4: error = skyjo_game_discard_draw_and_reveal(&game, finger, card); break;
            case 5: error = skyjo_game_replace_with_draw(&game, finger, card); break;
            case 6: error = skyjo_game_replace_with_discard(&game, finger, card); break;
            case 7: error = skyjo_game_reveal_hidden_card(&game, finger, card); break;
            case 9: error = skyjo_game_take_discard(&game); break;
            case 8:
                error = skyjo_game_score_and_deal_next_round(&game);
                rounds += error == SKYJO_OK;
                break;
            }
            if (error != SKYJO_OK)
            {
                rejected += 1;
                bool is_unchanged = memcmp(&before, &game, sizeof(game)) == 0;
                CHECK(is_unchanged, "seed %d, action %d changed the game but returned %d", seed, action, error);
            }
            accepted += error == SKYJO_OK;
            CHECK(count_cards(&game) == 150, "seed %d, action %d left %d cards", seed, action, count_cards(&game));
        }
    }
    CHECK(rounds > 0, "no rounds were scored");
    printf("random actions: %ld accepted, %ld rejected, %ld rounds scored\n", accepted, rejected, rounds);
}

int
main(void)
{
    test_single_low_card_does_not_clear();
    test_cleared_column_is_discarded();
    test_rules_limits();
    test_pile_bounds();
    test_random_actions();
    printf("all input tests passed\n");
    return 0;
}
