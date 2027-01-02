// Checks who is asked to reveal cards at the end of a round, and how the round is scored.

#include "test.h"

#define PLAYERS 4

/// Get the index of a card in the default deck by its value.
#define CARD(value) ((uint8_t)((value) + 2))

typedef enum last_action_t
{
    DISCARD_DRAW_AND_REVEAL,
    REPLACE_WITH_DRAW,
    REPLACE_WITH_DISCARD,
    LAST_ACTION_COUNT,
} last_action_t;

/// Take a card from the draw pile and reveal it in a hand.
static void
put(skyjo_game_t *game, int player, int finger, uint8_t card)
{
    CHECK(skyjo_pile_draw(&game->rules, &game->draw_pile, card) == SKYJO_OK, "ran out of card %d", card);
    game->players[player].hand.fingers[finger] = skyjo_finger_revealed(card);
}

/// Take the last turn of a round with each player left with some number of hidden cards, then finish the reveal.
static void
check_reveal(int ender, const int *hidden, last_action_t action)
{
    int last = (ender + PLAYERS - 1) % PLAYERS;
    skyjo_game_t game;
    CHECK(skyjo_game_new(&game, PLAYERS) == SKYJO_OK, "new");
    CHECK(skyjo_game_reveal_discard(&game, CARD(12)) == SKYJO_OK, "discard");

    // Revealing the drawn card's finger uses up one extra hidden card. Avoid columns of the same card.
    for (int p = 0; p < PLAYERS; ++p)
    {
        int left = hidden[p] + (p == last && action == DISCARD_DRAW_AND_REVEAL);
        for (int f = left; f < 12; ++f) put(&game, p, f, CARD(f % 3 + p * 3));
    }
    game.state = SKYJO_GAME_DRAW_OR_TAKE_DISCARD;
    game.player_start_index = (uint8_t)last;
    game.player_end_index = (uint8_t)ender;

    skyjo_result_t error = SKYJO_OK;
    switch (action)
    {
    case DISCARD_DRAW_AND_REVEAL:
        CHECK(skyjo_game_draw_card(&game, CARD(11)) == SKYJO_OK, "draw");
        error = skyjo_game_discard_draw_and_reveal(&game, (uint8_t)hidden[last], CARD(0));
        break;
    case REPLACE_WITH_DRAW:
        CHECK(skyjo_game_draw_card(&game, CARD(11)) == SKYJO_OK, "draw");
        error = skyjo_game_replace_with_draw(&game, 11, 0);
        break;
    default:
        CHECK(skyjo_game_take_discard(&game) == SKYJO_OK, "take");
        error = skyjo_game_replace_with_discard(&game, 11, 0);
        break;
    }
    CHECK(error == SKYJO_OK, "error %d", error);

    // Starting with the player who ended the round, each player reveals all their cards in turn.
    for (int i = 0; i < PLAYERS; ++i)
    {
        int p = (ender + i) % PLAYERS;
        for (int f = 0; f < hidden[p]; ++f)
        {
            int player = skyjo_game_get_player_index(&game);
            CHECK(
                game.state == SKYJO_GAME_REVEAL_HIDDEN_CARDS && player == p,
                "action %d, hidden cards [%d %d %d %d], ender %d: in state %d for player %d, want player %d to reveal",
                action,
                hidden[0],
                hidden[1],
                hidden[2],
                hidden[3],
                ender,
                game.state,
                player,
                p);
            // Alternate cards so that columns don't clear.
            uint8_t card = f % 2 ? CARD(10) : CARD(12);
            CHECK(skyjo_game_reveal_hidden_card(&game, (uint8_t)f, card) == SKYJO_OK, "reveal");
        }
    }
    CHECK(
        game.state == SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND,
        "action %d, hidden cards [%d %d %d %d], ender %d: in state %d, want scoring",
        action,
        hidden[0],
        hidden[1],
        hidden[2],
        hidden[3],
        ender,
        game.state);
}

static void
test_reveal_order(void)
{
    // Every combination of 0 to 2 hidden cards for everyone but the player who ended the round.
    int count = 0;
    for (int ender = 0; ender < PLAYERS; ++ender)
    {
        for (int combination = 0; combination < 27; ++combination)
        {
            int hidden[PLAYERS] = {0};
            hidden[(ender + 1) % PLAYERS] = combination % 3;
            hidden[(ender + 2) % PLAYERS] = combination / 3 % 3;
            hidden[(ender + 3) % PLAYERS] = combination / 9;
            for (int action = 0; action < LAST_ACTION_COUNT; ++action)
            {
                check_reveal(ender, hidden, (last_action_t)action);
                count += 1;
            }
        }
    }
    printf("%d final reveals in the right order\n", count);
}

/// Score a round where each player's hand adds up to the given number, from -4 to 24.
static void
check_score(const char *name, int ender, const int *hands, const int *want)
{
    skyjo_game_t game;
    CHECK(skyjo_game_new(&game, 3) == SKYJO_OK, "new");
    for (int p = 0; p < 3; ++p)
    {
        for (int f = 0; f < 12; ++f) game.players[p].hand.fingers[f] = skyjo_finger_cleared();
        game.players[p].hand.fingers[0] = skyjo_finger_revealed(CARD(hands[p] / 2));
        game.players[p].hand.fingers[3] = skyjo_finger_revealed(CARD(hands[p] - hands[p] / 2));
        game.players[p].score = (int16_t)(10 * p);
    }
    game.player_end_index = (uint8_t)ender;
    game.state = SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND;
    CHECK(skyjo_game_score_and_deal_next_round(&game) == SKYJO_OK, "%s", name);
    for (int p = 0; p < 3; ++p)
    {
        int points = game.players[p].score - 10 * p;
        CHECK(points == want[p], "%s: player %d got %d points, want %d", name, p, points, want[p]);
    }
}

/// Try to reveal every finger as every card, including a few that are out of bounds.
static void
test_reveal_validation(void)
{
    skyjo_game_t game;
    CHECK(skyjo_game_new(&game, 2) == SKYJO_OK, "new");
    CHECK(skyjo_game_reveal_discard(&game, CARD(12)) == SKYJO_OK, "discard");

    // Player 0 ended the round. Player 1 has a cleared column, hidden fingers 3 and 4, and the rest revealed.
    for (int f = 0; f < 12; ++f) put(&game, 0, f, CARD(f % 3));
    for (int f = 5; f < 12; ++f) put(&game, 1, f, CARD(f % 3 + 3));
    for (int f = 0; f < 3; ++f) game.players[1].hand.fingers[f] = skyjo_finger_cleared();
    while (game.draw_pile.card_value_counts[CARD(7)] > 0)
    {
        CHECK(skyjo_pile_draw(&game.rules, &game.draw_pile, CARD(7)) == SKYJO_OK, "draw");
    }
    game.player_end_index = 0;
    game.player_start_index = 1;
    game.state = SKYJO_GAME_REVEAL_HIDDEN_CARDS;

    for (int f = 0; f <= UINT8_MAX; ++f)
    {
        for (int card = 0; card <= UINT8_MAX; ++card)
        {
            skyjo_result_t want = SKYJO_OK;
            if (f >= 12) want = SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS;
            else if (card >= 15) want = SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
            else if (card == CARD(7)) want = SKYJO_ERROR_DRAW_IS_EXAUSTED;
            else if (f < 3) want = SKYJO_ERROR_FINGER_IS_CLEARED;
            else if (f >= 5) want = SKYJO_ERROR_FINGER_IS_REVEALED;

            skyjo_game_t copy = game;
            skyjo_result_t error = skyjo_game_reveal_hidden_card(&copy, (uint8_t)f, (uint8_t)card);
            CHECK((error == SKYJO_OK) == (want == SKYJO_OK), "finger %d, card %d: %d, want %d", f, card, error, want);
            // When only one thing is wrong, the error should say what.
            if (card < 15 && card != CARD(7)) CHECK(error == want, "finger %d: error %d, want %d", f, error, want);
        }
    }

    // Neither function works in any other state.
    for (int state = SKYJO_GAME_REVEAL_DISCARD; state <= SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND; ++state)
    {
        skyjo_game_t copy = game;
        copy.state = (skyjo_game_state_t)state;
        skyjo_result_t error = skyjo_game_score_and_deal_next_round(&copy);
        CHECK(error != SKYJO_OK, "scored in state %d with hidden cards", state);
        if (state == SKYJO_GAME_REVEAL_HIDDEN_CARDS) continue;
        CHECK(error == SKYJO_ERROR_MUST_SCORE_AND_DEAL_NEXT_ROUND || state == SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND, "%d", error);
        error = skyjo_game_reveal_hidden_card(&copy, 3, CARD(5));
        CHECK(error == SKYJO_ERROR_MUST_REVEAL_HIDDEN_CARDS, "revealed in state %d: %d", state, error);
    }
    printf("reveal validation passed\n");
}

static void
test_scoring(void)
{
    check_score("tie, from RULES.md", 0, (int[]){10, 24, 10}, (int[]){20, 24, 10});
    check_score("ender is lowest", 0, (int[]){5, 24, 10}, (int[]){5, 24, 10});
    check_score("ender is beaten", 1, (int[]){5, 24, 10}, (int[]){5, 48, 10});
    check_score("last player ends", 2, (int[]){5, 24, 10}, (int[]){5, 24, 20});
    check_score("negative and beaten", 0, (int[]){-2, -3, 10}, (int[]){-2, -3, 10});
    check_score("negative tie", 1, (int[]){-3, -3, 10}, (int[]){-3, -3, 10});
    check_score("zero tie", 0, (int[]){0, 0, 10}, (int[]){0, 0, 10});
    check_score("beaten by a negative", 0, (int[]){1, -4, 10}, (int[]){2, -4, 10});
    printf("scoring passed\n");
}

int
main(void)
{
    test_scoring();
    test_reveal_order();
    test_reveal_validation();
    return 0;
}
