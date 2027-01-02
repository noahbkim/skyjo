// Plays whole games on an independent model of a real table (a shuffled deck, a stack of discards, and cards dealt face
// down) and checks that skyjo_game_t agrees with it after every action, including the final reveal and scoring.

#include "test.h"

#define MAX_CARDS 256

typedef enum slot_state_t
{
    HIDDEN,
    REVEALED,
    CLEARED,
} slot_state_t;

typedef struct slot_t
{
    int card;
    slot_state_t state;
} slot_t;

typedef struct table_t
{
    const skyjo_rules_t *rules;
    int rows, fingers, players;
    int deck[MAX_CARDS], deck_count;
    int discards[MAX_CARDS], discard_count;
    slot_t hands[SKYJO_PLAYER_MAX][SKYJO_FINGER_MAX];
    int drawn;   // -1 if the current player hasn't drawn
    int current; // Whose turn it is
    int ender;   // Who revealed all their cards first, or -1
    bool is_done;
    int reshuffles, clears;
    int final_reveals, final_clears;
} table_t;

// MARK: Table

static void
table_shuffle(table_t *table)
{
    for (int i = table->deck_count - 1; i > 0; --i)
    {
        int j = random_below(i + 1);
        int card = table->deck[i];
        table->deck[i] = table->deck[j];
        table->deck[j] = card;
    }
}

static void
table_deal(table_t *table, const skyjo_rules_t *rules, int players)
{
    *table = (table_t){.rules = rules, .players = players, .drawn = -1, .ender = -1};
    table->rows = rules->hand_row_count;
    table->fingers = rules->hand_row_count * rules->hand_column_count;
    for (int i = 0; i < rules->card_value_count; ++i)
    {
        for (int n = 0; n < rules->card_value_counts[i]; ++n) table->deck[table->deck_count++] = i;
    }
    table_shuffle(table);
    for (int p = 0; p < players; ++p)
    {
        for (int f = 0; f < table->fingers; ++f) table->hands[p][f].card = table->deck[--table->deck_count];
    }
    table->discards[table->discard_count++] = table->deck[--table->deck_count];
}

static void
table_clear_column(table_t *table, int player, int finger)
{
    slot_t *column = &table->hands[player][finger / table->rows * table->rows];
    for (int i = 0; i < table->rows; ++i)
    {
        if (column[i].state != REVEALED || column[i].card != column[0].card) return;
    }
    for (int i = 0; i < table->rows; ++i)
    {
        column[i].state = CLEARED;
        table->discards[table->discard_count++] = column[i].card;
    }
    table->clears += 1;
}

static int
table_count_hidden(const table_t *table, int player)
{
    int count = 0;
    for (int f = 0; f < table->fingers; ++f) count += table->hands[player][f].state == HIDDEN;
    return count;
}

/// Once the round is done, move on to the next player with hidden cards, if there are any.
static void
table_find_revealer(table_t *table)
{
    for (int i = 0; i < table->players && table_count_hidden(table, table->current) == 0; ++i)
    {
        table->current = (table->current + 1) % table->players;
    }
}

static void
table_end_turn(table_t *table)
{
    if (table->ender < 0 && table_count_hidden(table, table->current) == 0) table->ender = table->current;
    table->drawn = -1;
    table->current = (table->current + 1) % table->players;
    table->is_done = table->current == table->ender;
    if (table->is_done) table_find_revealer(table);
}

static void
table_draw(table_t *table)
{
    table->drawn = table->deck[--table->deck_count];
    if (table->deck_count > 0) return;

    // Shuffle everything but the top discard back into the deck.
    int top = table->discards[--table->discard_count];
    while (table->discard_count > 0) table->deck[table->deck_count++] = table->discards[--table->discard_count];
    table->discards[table->discard_count++] = top;
    table_shuffle(table);
    table->reshuffles += 1;
}

static void
table_replace(table_t *table, int finger, int card)
{
    slot_t *slot = &table->hands[table->current][finger];
    table->discards[table->discard_count++] = slot->card;
    *slot = (slot_t){.card = card, .state = REVEALED};
    table_clear_column(table, table->current, finger);
    table_end_turn(table);
}

static void
table_discard_and_reveal(table_t *table, int finger)
{
    table->discards[table->discard_count++] = table->drawn;
    table->hands[table->current][finger].state = REVEALED;
    table_clear_column(table, table->current, finger);
    table_end_turn(table);
}

static void
table_reveal_hidden(table_t *table, int finger)
{
    int clears = table->clears;
    table->hands[table->current][finger].state = REVEALED;
    table_clear_column(table, table->current, finger);
    table_find_revealer(table);
    table->final_reveals += 1;
    table->final_clears += table->clears - clears;
}

static int
table_get_score(const table_t *table, int player)
{
    int score = 0;
    for (int f = 0; f < table->fingers; ++f)
    {
        slot_t slot = table->hands[player][f];
        if (slot.state == REVEALED) score += table->rules->card_values[slot.card];
    }
    return score;
}

/// Check every part of the game against the table.
static void
table_check(const table_t *table, const skyjo_game_t *game, int seed)
{
    int deck[SKYJO_CARD_VALUE_MAX] = {0};
    int hidden[SKYJO_CARD_VALUE_MAX] = {0};
    int discards[SKYJO_CARD_VALUE_MAX] = {0};
    for (int i = 0; i < table->deck_count; ++i) deck[table->deck[i]] += 1;
    for (int i = 0; i < table->discard_count - 1; ++i) discards[table->discards[i]] += 1;

    for (int p = 0; p < table->players; ++p)
    {
        int score = 0;
        for (int f = 0; f < table->fingers; ++f)
        {
            slot_t slot = table->hands[p][f];
            skyjo_finger_t finger = game->players[p].hand.fingers[f];
            CHECK((int)finger.state == (int)slot.state, "seed %d, player %d, finger %d", seed, p, f);
            if (slot.state == HIDDEN) hidden[slot.card] += 1;
            if (slot.state == REVEALED)
            {
                CHECK(finger.card_value_index == slot.card, "seed %d, player %d, finger %d", seed, p, f);
                score += table->rules->card_values[slot.card];
            }
        }
        CHECK(skyjo_hand_get_score(&game->rules, &game->players[p].hand) == score, "seed %d, player %d", seed, p);
    }

    // Until the first reshuffle, the draw pile also accounts for hidden cards.
    CHECK(game->hidden_pile_is_set == (table->reshuffles > 0), "seed %d", seed);
    for (int i = 0; i < table->rules->card_value_count; ++i)
    {
        int draw_expected = deck[i] + (table->reshuffles > 0 ? 0 : hidden[i]);
        int hidden_expected = table->reshuffles > 0 ? hidden[i] : 0;
        CHECK(game->draw_pile.card_value_counts[i] == draw_expected, "seed %d, card %d", seed, i);
        CHECK(game->hidden_pile.card_value_counts[i] == hidden_expected, "seed %d, card %d", seed, i);
        CHECK(game->discard_pile.card_value_counts[i] == discards[i], "seed %d, card %d", seed, i);
    }

    CHECK(game->discard_card_value_index == table->discards[table->discard_count - 1], "seed %d", seed);

    // It's nobody's turn once every card is revealed.
    bool is_revealed = true;
    for (int p = 0; p < table->players; ++p) is_revealed &= table_count_hidden(table, p) == 0;
    int player = skyjo_game_get_player_index(game);
    CHECK(is_revealed || player == table->current, "seed %d, player %d, want %d", seed, player, table->current);

    skyjo_game_state_t state = SKYJO_GAME_DRAW_OR_TAKE_DISCARD;
    if (table->is_done) state = is_revealed ? SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND : SKYJO_GAME_REVEAL_HIDDEN_CARDS;
    if (table->drawn >= 0)
    {
        state = SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;
        CHECK(game->draw_card_value_index == table->drawn, "seed %d", seed);
    }
    CHECK(game->state == state, "seed %d, state %d, want %d", seed, game->state, state);
}

// MARK: Strategy

/// Pick a finger for a card, and return whether placing it there looks worthwhile.
static bool
choose_finger(const table_t *table, int card, int *finger)
{
    const slot_t *hand = table->hands[table->current];

    // Sometimes chase matching columns, so that clears are common.
    if (random_below(2))
    {
        for (int f = 0; f < table->fingers; ++f)
        {
            if (hand[f].state != REVEALED || hand[f].card != card) continue;
            int start = f / table->rows * table->rows;
            for (int i = start; i < start + table->rows; ++i)
            {
                if (hand[i].state == REVEALED && hand[i].card == card) continue;
                *finger = i;
                return true;
            }
        }
    }

    // Otherwise replace the worst card, assuming hidden cards are average.
    int worst = -1000;
    for (int f = 0; f < table->fingers; ++f)
    {
        if (hand[f].state == CLEARED) continue;
        int value = hand[f].state == HIDDEN ? 5 : table->rules->card_values[hand[f].card];
        if (value > worst)
        {
            worst = value;
            *finger = f;
        }
    }
    return table->rules->card_values[card] < worst - 1;
}

/// Find a revealed card to swap, which draws out the round without revealing anything.
static bool
choose_stall(const table_t *table, int *finger)
{
    for (int f = 0; f < table->fingers; ++f)
    {
        if (table->hands[table->current][f].state != REVEALED) continue;
        *finger = f;
        return true;
    }
    return false;
}

// MARK: Rounds

/// Play one round up to scoring. The first round has no starting player yet, so pass -1.
static table_t
play_round(skyjo_game_t *game, const skyjo_rules_t *rules, int players, int start, int stall_turns, int seed)
{
    table_t table;
    table_deal(&table, rules, players);

    CHECK(skyjo_game_reveal_discard(game, (uint8_t)table.discards[0]) == SKYJO_OK, "seed %d", seed);

    // Each player reveals two random cards.
    for (int reveal = 0; reveal < 2; ++reveal)
    {
        for (int i = 0; i < players; ++i)
        {
            int p = ((start < 0 ? 0 : start) + i) % players;
            int finger;
            do finger = random_below(table.fingers);
            while (table.hands[p][finger].state != HIDDEN);
            table.hands[p][finger].state = REVEALED;
            uint8_t card = (uint8_t)table.hands[p][finger].card;
            skyjo_result_t error = reveal == 0 ? skyjo_game_reveal_first_card(game, (uint8_t)finger, card)
                                              : skyjo_game_reveal_second_card(game, (uint8_t)finger, card);
            CHECK(error == SKYJO_OK, "seed %d, reveal %d, player %d, error %d", seed, reveal, p, error);
        }
    }

    // The highest sum starts the first round, and whoever ended the last round starts the others.
    table.current = start < 0 ? 0 : start;
    for (int p = 1; p < players && start < 0; ++p)
    {
        if (table_get_score(&table, p) > table_get_score(&table, table.current)) table.current = p;
    }
    table_check(&table, game, seed);

    int last_turns = 0;
    for (int turn = 0; !table.is_done; ++turn)
    {
        CHECK(turn < 10000, "seed %d never ended", seed);
        last_turns += table.ender >= 0;
        bool is_stalling = turn < stall_turns;
        slot_t *hand = table.hands[table.current];
        int finger = 0;
        skyjo_result_t error;

        if (!is_stalling && choose_finger(&table, table.discards[table.discard_count - 1], &finger))
        {
            CHECK(skyjo_game_take_discard(game) == SKYJO_OK, "seed %d", seed);
            error = skyjo_game_replace_with_discard(game, (uint8_t)finger, (uint8_t)hand[finger].card);
            table_replace(&table, finger, table.discards[--table.discard_count]);
        }
        else
        {
            table_draw(&table);
            error = skyjo_game_draw_card(game, (uint8_t)table.drawn);
            CHECK(error == SKYJO_OK, "seed %d, turn %d, draw error %d", seed, turn, error);
            table_check(&table, game, seed);

            bool is_kept = is_stalling && choose_stall(&table, &finger);
            if (!is_kept) is_kept = choose_finger(&table, table.drawn, &finger);
            if (is_kept || table_count_hidden(&table, table.current) == 0)
            {
                error = skyjo_game_replace_with_draw(game, (uint8_t)finger, (uint8_t)hand[finger].card);
                table_replace(&table, finger, table.drawn);
            }
            else
            {
                do finger = random_below(table.fingers);
                while (hand[finger].state != HIDDEN);
                error = skyjo_game_discard_draw_and_reveal(game, (uint8_t)finger, (uint8_t)hand[finger].card);
                table_discard_and_reveal(&table, finger);
            }
        }
        CHECK(error == SKYJO_OK, "seed %d, turn %d, error %d", seed, turn, error);
        table_check(&table, game, seed);
    }
    CHECK(last_turns == players - 1, "seed %d, %d turns after the round ended", seed, last_turns);

    while (table_count_hidden(&table, table.current) > 0)
    {
        int finger;
        do finger = random_below(table.fingers);
        while (table.hands[table.current][finger].state != HIDDEN);
        uint8_t card = (uint8_t)table.hands[table.current][finger].card;
        skyjo_result_t error = skyjo_game_reveal_hidden_card(game, (uint8_t)finger, card);
        CHECK(error == SKYJO_OK, "seed %d, final reveal error %d", seed, error);
        table_reveal_hidden(&table, finger);
        table_check(&table, game, seed);
    }
    return table;
}

/// Score a finished round, then check the totals and the next deal. Returns the highest total.
static int
score_round(skyjo_game_t *game, const table_t *table, int *totals, int seed)
{
    int end_score = table_get_score(table, table->ender);
    bool is_doubled = false;
    for (int p = 0; p < table->players; ++p)
    {
        int score = table_get_score(table, p);
        totals[p] += score;
        is_doubled |= p != table->ender && score <= end_score && end_score > 0;
    }
    if (is_doubled) totals[table->ender] += end_score;

    skyjo_result_t error = skyjo_game_score_and_deal_next_round(game);
    CHECK(error == SKYJO_OK, "seed %d, scoring error %d", seed, error);
    int highest = totals[0];
    for (int p = 0; p < table->players; ++p)
    {
        int total = game->players[p].score;
        CHECK(total == totals[p], "seed %d, player %d has %d points, want %d", seed, p, total, totals[p]);
        if (totals[p] > highest) highest = totals[p];
    }
    return highest;
}

/// Check that a new round starts from scratch.
static void
check_deal(const skyjo_game_t *game, const table_t *table, int seed)
{
    CHECK(game->state == SKYJO_GAME_REVEAL_DISCARD, "seed %d, state %d", seed, game->state);
    CHECK(skyjo_game_get_player_index(game) == table->ender, "seed %d", seed);
    CHECK(!skyjo_game_is_round_ending(game), "seed %d", seed);
    for (int p = 0; p < table->players; ++p)
    {
        int hidden = skyjo_hand_get_count_hidden(&game->rules, &game->players[p].hand);
        CHECK(hidden == table->fingers, "seed %d, player %d was dealt %d cards", seed, p, hidden);
    }
}

static void
play_games(int rows, int columns, int stall_turns)
{
    skyjo_rules_t rules = SKYJO_RULES;
    rules.hand_row_count = (uint8_t)rows;
    rules.hand_column_count = (uint8_t)columns;
    int rounds = 0, reshuffled = 0, reshuffled_again = 0, clears = 0, final_reveals = 0, final_clears = 0;
    for (int players = 2; players <= SKYJO_PLAYER_MAX && players * rows * columns + 3 <= 150; ++players)
    {
        for (int i = 0; i < 60; ++i)
        {
            int seed = i * 16 + players;
            random_seed((uint64_t)seed);
            skyjo_game_t game;
            CHECK(skyjo_game_new_with(&game, rules, (uint8_t)players) == SKYJO_OK, "seed %d", seed);

            int totals[SKYJO_PLAYER_MAX] = {0};
            int start = -1;
            while (true)
            {
                table_t table = play_round(&game, &rules, players, start, stall_turns, seed);
                rounds += 1;
                reshuffled += table.reshuffles > 0;
                reshuffled_again += table.reshuffles > 1;
                clears += table.clears;
                final_reveals += table.final_reveals;
                final_clears += table.final_clears;
                start = table.ender;

                // Stop at 100 points without checking what comes next, since the end of the game isn't implemented.
                if (score_round(&game, &table, totals, seed) >= 100) break;
                check_deal(&game, &table, seed);
            }
        }
    }
    CHECK(final_clears > 0 || rows > 3, "no columns were cleared by the final reveal");
    CHECK(stall_turns == 0 || reshuffled_again > 0, "no round reshuffled twice");
    printf(
        "%dx%d %-7s %d rounds (%d reshuffled, %d repeatedly), %d final reveals, %d columns cleared (%d by final reveals)\n",
        rows,
        columns,
        stall_turns > 0 ? "stalled" : "normal",
        rounds,
        reshuffled,
        reshuffled_again,
        final_reveals,
        clears,
        final_clears);
}

int
main(void)
{
    for (int stall_turns = 0; stall_turns <= 200; stall_turns += 200)
    {
        play_games(3, 4, stall_turns);
        play_games(4, 3, stall_turns);
        if (SKYJO_FINGER_MAX >= 20) play_games(4, 5, stall_turns);
    }
    return 0;
}
