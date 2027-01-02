#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

/// The maximum number of players in a game.
#ifndef SKYJO_PLAYER_MAX
#define SKYJO_PLAYER_MAX 8
#endif

/// The maximum number of cards in a hand.
#ifndef SKYJO_FINGER_MAX
#define SKYJO_FINGER_MAX 12
#endif

/// The maximum number of unique card values.
#ifndef SKYJO_CARD_VALUE_MAX
#define SKYJO_CARD_VALUE_MAX 15
#endif

static_assert(SKYJO_CARD_VALUE_MAX <= (UINT8_MAX >> 2), "skyjo.h only supports 63 or fewer unique cards");

// MARK: Error

typedef enum skyjo_result_t : uint8_t
{
    SKYJO_OK,
    SKYJO_ERROR_MUST_REVEAL_DISCARD,
    SKYJO_ERROR_MUST_REVEAL_FIRST_CARD,
    SKYJO_ERROR_MUST_REVEAL_SECOND_CARD,
    SKYJO_ERROR_MUST_DRAW_OR_TAKE_DISCARD,
    SKYJO_ERROR_MUST_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW,
    SKYJO_ERROR_MUST_REPLACE_WITH_DISCARD,
    SKYJO_ERROR_MUST_REVEAL_HIDDEN_CARDS,
    SKYJO_ERROR_MUST_SCORE_AND_DEAL_NEXT_ROUND,
    SKYJO_ERROR_GAME_IS_ILLEGAL,
    SKYJO_ERROR_FINGER_IS_REVEALED,
    SKYJO_ERROR_FINGER_IS_CLEARED,
    SKYJO_ERROR_DRAW_IS_EXAUSTED,
    SKYJO_ERROR_TOO_MANY_PLAYERS,
    SKYJO_ERROR_TOO_FEW_PLAYERS,
    SKYJO_ERROR_TOO_MANY_FINGERS,
    SKYJO_ERROR_TOO_FEW_COLUMNS,
    SKYJO_ERROR_TOO_FEW_ROWS,
    SKYJO_ERROR_TOO_MANY_CARDS,
    SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS,
    SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS,
} skyjo_result_t;

// MARK: Rules

/// Enables configuration of the game within compile-time limits.
typedef struct skyjo_rules_t
{
    uint8_t hand_row_count;
    uint8_t hand_column_count;
    uint8_t card_value_count;
    uint8_t card_value_counts[SKYJO_CARD_VALUE_MAX];
    int16_t card_values[SKYJO_CARD_VALUE_MAX];
} skyjo_rules_t;

/// Default Skyjo rules.
static const skyjo_rules_t SKYJO_RULES = {
    .hand_row_count = 3,
    .hand_column_count = 4,
    .card_value_count = 15,
    .card_value_counts = {5, 10, 15, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10},
    .card_values = {-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
};

/// Get the number of cards in a player's hand.
static inline uint8_t
skyjo_rules_get_finger_count(const skyjo_rules_t *rules)
{
    return rules->hand_row_count * rules->hand_column_count;
}

/// Get the number of cards in the deck.
static inline uint16_t
skyjo_rules_get_card_count(const skyjo_rules_t *rules)
{
    uint16_t count = 0;
    for (uint8_t i = 0; i < rules->card_value_count; ++i)
    {
        count += rules->card_value_counts[i];
    }
    return count;
}

// MARK: Pile

/// An opaque draw or discard pile. Defers randomization until an action requires it.
typedef struct skyjo_pile_t
{
    uint8_t card_value_counts[SKYJO_CARD_VALUE_MAX];
} skyjo_pile_t;

/// Construct a draw pile defined by the rules.
static inline skyjo_pile_t
skyjo_pile_new(const skyjo_rules_t *rules)
{
    skyjo_pile_t pile = {};
    for (uint8_t i = 0; i < rules->card_value_count; ++i)
    {
        pile.card_value_counts[i] = rules->card_value_counts[i];
    }
    return pile;
}

/// Check whether a pile of cards is empty.
static inline bool
skyjo_pile_is_empty(const skyjo_rules_t *rules, const skyjo_pile_t *pile)
{
    for (uint8_t i = 0; i < rules->card_value_count; ++i)
    {
        if (pile->card_value_counts[i] > 0)
        {
            return false;
        }
    }
    return true;
}

/// Count the number of cards in a pile.
static inline uint16_t
skyjo_pile_get_count(const skyjo_rules_t *rules, const skyjo_pile_t *pile)
{
    uint16_t count = 0;
    for (uint8_t i = 0; i < rules->card_value_count; ++i)
    {
        count += pile->card_value_counts[i];
    }
    return count;
}

/// Remove a card from a pile without validating.
static inline void
skyjo_pile_draw_unchecked(skyjo_pile_t *pile, uint8_t card_value_index)
{
    pile->card_value_counts[card_value_index] -= 1;
}

/// Remove a card from a pile.
static inline skyjo_result_t
skyjo_pile_draw(const skyjo_rules_t *rules, skyjo_pile_t *pile, uint8_t card_value_index)
{
    if (card_value_index >= rules->card_value_count) return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
    if (pile->card_value_counts[card_value_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;

    skyjo_pile_draw_unchecked(pile, card_value_index);
    return SKYJO_OK;
}

/// Add n of the same card to a pile without validating.
static inline void
skyjo_pile_discard_many_unchecked(skyjo_pile_t *pile, uint8_t card_value_index, uint8_t n)
{
    pile->card_value_counts[card_value_index] += n;
}

/// Add a card to a pile without validating.
static inline void
skyjo_pile_discard_unchecked(skyjo_pile_t *pile, uint8_t card_value_index)
{
    skyjo_pile_discard_many_unchecked(pile, card_value_index, 1);
}

/// Add n of the same card to a pile.
static inline skyjo_result_t
skyjo_pile_discard_many(const skyjo_rules_t *rules, skyjo_pile_t *pile, uint8_t card_value_index, uint8_t n)
{
    if (card_value_index >= rules->card_value_count) return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
    if (pile->card_value_counts[card_value_index] + n > rules->card_value_counts[card_value_index])
        return SKYJO_ERROR_TOO_MANY_CARDS;

    skyjo_pile_discard_many_unchecked(pile, card_value_index, n);
    return SKYJO_OK;
}

/// Add a card to a pile.
static inline skyjo_result_t
skyjo_pile_discard(const skyjo_rules_t *rules, skyjo_pile_t *pile, uint8_t card_value_index)
{
    return skyjo_pile_discard_many(rules, pile, card_value_index, 1);
}

// MARK: Finger

/// Whether a card is hidden, revealed, or cleared.
typedef enum skyjo_finger_state_t : uint8_t
{
    SKYJO_FINGER_HIDDEN = 0, // Zero-initialization is all hidden
    SKYJO_FINGER_REVEALED,
    SKYJO_FINGER_CLEARED,
} skyjo_finger_state_t;

/// Packs whether a card is hidden or cleared into the top two bits of its value.
typedef struct skyjo_finger_t
{
    skyjo_finger_state_t state: 2;
    uint8_t card_value_index: 6;
} skyjo_finger_t;

/// Get the value of a card based on its index.
static inline int16_t
skyjo_finger_get_value(const skyjo_rules_t *rules, skyjo_finger_t finger)
{
    return rules->card_values[finger.card_value_index];
}

/// Create a hidden card.
static inline skyjo_finger_t
skyjo_finger_hidden()
{
    return (skyjo_finger_t){.state = SKYJO_FINGER_HIDDEN};
}

/// Create a revealed card.
static inline skyjo_finger_t
skyjo_finger_revealed(uint8_t card_value_index)
{
    return (skyjo_finger_t){.state = SKYJO_FINGER_REVEALED, .card_value_index = card_value_index};
}

/// Create a cleared finger.
static inline skyjo_finger_t
skyjo_finger_cleared()
{
    return (skyjo_finger_t){.state = SKYJO_FINGER_CLEARED};
}

/// Check whether a finger is hidden.
static inline bool
skyjo_finger_is_hidden(skyjo_finger_t finger)
{
    return finger.state == SKYJO_FINGER_HIDDEN;
}

/// Check whether a finger is revealed.
static inline bool
skyjo_finger_is_revealed(skyjo_finger_t finger)
{
    return finger.state == SKYJO_FINGER_REVEALED;
}

/// Check whether a finger is cleared.
static inline bool
skyjo_finger_is_cleared(skyjo_finger_t finger)
{
    return finger.state == SKYJO_FINGER_CLEARED;
}

// MARK: Hand

/// Represents a player's grid of cards.
typedef struct skyjo_hand_t
{
    skyjo_finger_t fingers[SKYJO_FINGER_MAX];
} skyjo_hand_t;

/// Check whether all fingers in a hand are either revealed or cleared.
static inline bool
skyjo_hand_is_revealed(const skyjo_rules_t *rules, const skyjo_hand_t *hand)
{
    for (uint8_t i = 0; i < skyjo_rules_get_finger_count(rules); ++i)
    {
        if (skyjo_finger_is_hidden(hand->fingers[i]))
        {
            return false;
        }
    }
    return true;
}

/// Get the aggregate score of revealed cards in a player's hand.
static inline int16_t
skyjo_hand_get_score(const skyjo_rules_t *rules, const skyjo_hand_t *hand)
{
    int16_t score = 0;
    for (uint8_t i = 0; i < skyjo_rules_get_finger_count(rules); ++i)
    {
        if (skyjo_finger_is_revealed(hand->fingers[i]))
        {
            score += skyjo_finger_get_value(rules, hand->fingers[i]);
        }
    }
    return score;
}

/// Get the number of hidden cards in a player's hand.
static inline uint8_t
skyjo_hand_get_count_hidden(const skyjo_rules_t *rules, const skyjo_hand_t *hand)
{
    uint8_t count = 0;
    for (uint8_t i = 0; i < skyjo_rules_get_finger_count(rules); ++i)
    {
        if (skyjo_finger_is_hidden(hand->fingers[i]))
        {
            count += 1;
        }
    }
    return count;
}

/// Get the number of revealed cards in a player's hand.
static inline uint8_t
skyjo_hand_get_count_revealed(const skyjo_rules_t *rules, const skyjo_hand_t *hand)
{
    uint8_t count = 0;
    for (uint8_t i = 0; i < skyjo_rules_get_finger_count(rules); ++i)
    {
        if (skyjo_finger_is_revealed(hand->fingers[i]))
        {
            count += 1;
        }
    }
    return count;
}

/// Get the number of cleared cards in a player's hand.
static inline uint8_t
skyjo_hand_get_count_cleared(const skyjo_rules_t *rules, const skyjo_hand_t *hand)
{
    uint8_t count = 0;
    for (uint8_t i = 0; i < skyjo_rules_get_finger_count(rules); ++i)
    {
        if (skyjo_finger_is_cleared(hand->fingers[i]))
        {
            count += 1;
        }
    }
    return count;
}

/// Reveal a card in a player's hand without validating.
static inline void
skyjo_hand_reveal_unchecked(
    const skyjo_rules_t *rules,
    skyjo_hand_t *hand,
    uint8_t finger_index,
    uint8_t card_value_index)
{
    hand->fingers[finger_index] = skyjo_finger_revealed(card_value_index);

    // Clear the column if all card indices are the same.
    uint8_t column_start = (finger_index / rules->hand_row_count) * rules->hand_row_count;
    uint8_t column_end = column_start + rules->hand_row_count;
    for (uint8_t i = column_start; i < column_end; ++i)
    {
        skyjo_finger_t finger = hand->fingers[i];
        if (!skyjo_finger_is_revealed(finger) || finger.card_value_index != card_value_index)
        {
            break;
        }
        else if (i + 1 == column_end)
        {
            for (uint8_t i = column_start; i < column_end; ++i)
            {
                hand->fingers[i] = skyjo_finger_cleared();
            }
        }
    }
}

/// Reveal a card in a player's hand.
static inline skyjo_result_t
skyjo_hand_reveal(const skyjo_rules_t *rules, skyjo_hand_t *hand, uint8_t finger_index, uint8_t card_value_index)
{
    if (finger_index >= skyjo_rules_get_finger_count(rules)) return SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS;
    if (card_value_index >= rules->card_value_count) return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
    if (skyjo_finger_is_cleared(hand->fingers[finger_index])) return SKYJO_ERROR_FINGER_IS_CLEARED;

    skyjo_hand_reveal_unchecked(rules, hand, finger_index, card_value_index);
    return SKYJO_OK;
}

/// Hide a card in a player's hand without validating.
static inline void
skyjo_hand_hide_unchecked(skyjo_hand_t *hand, uint8_t finger_index)
{
    hand->fingers[finger_index] = skyjo_finger_hidden();
}

/// Hide a card in a player's hand.
static inline skyjo_result_t
skyjo_hand_hide(const skyjo_rules_t *rules, skyjo_hand_t *hand, uint8_t finger_index)
{
    if (finger_index >= skyjo_rules_get_finger_count(rules)) return SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS;

    skyjo_hand_hide_unchecked(hand, finger_index);
    return SKYJO_OK;
}

// MARK: Player

/// Represents a player's score and grid of cards.
typedef struct skyjo_player_t
{
    int16_t score;
    uint16_t turn_count_last_revealed; // turn_index / player_count + 1
    skyjo_hand_t hand;
} skyjo_player_t;

/// Zero a player's score and hide their cards.
static inline void
skyjo_player_new(skyjo_player_t *player)
{
    *player = (skyjo_player_t){};
    player->score = 0;
    for (uint8_t i = 0; i < SKYJO_FINGER_MAX; ++i)
    {
        player->hand.fingers[i] = skyjo_finger_hidden();
    }
}

// MARK: Game

/// The current game state, splitting draw turns into two actions.
typedef enum skyjo_game_state_t : uint8_t
{
    SKYJO_GAME_REVEAL_DISCARD = 0,
    SKYJO_GAME_REVEAL_FIRST_CARD,
    SKYJO_GAME_REVEAL_SECOND_CARD,
    SKYJO_GAME_DRAW_OR_TAKE_DISCARD,
    SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW,
    SKYJO_GAME_REPLACE_WITH_DISCARD,
    SKYJO_GAME_REVEAL_HIDDEN_CARDS,
    SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND,
} skyjo_game_state_t;

/// A complete representation of a multi-round Skyjo game.
typedef struct skyjo_game_t
{
    skyjo_rules_t rules;
    // Game state
    uint16_t round_index;
    uint16_t turn_index;
    skyjo_game_state_t state;
    // Draw pile state
    skyjo_pile_t draw_pile;
    uint8_t draw_card_value_index;
    // Discard pile state
    skyjo_pile_t discard_pile;
    uint8_t discard_card_value_index;
    // Hidden pile state (used when shuffling discards)
    skyjo_pile_t hidden_pile;
    bool hidden_pile_is_set;
    // Players
    uint8_t player_count;
    uint8_t player_start_index;
    uint8_t player_end_index;
    skyjo_player_t players[SKYJO_PLAYER_MAX];
} skyjo_game_t;

/// Construct a new Skyjo game without validating.
static inline void
skyjo_game_new_unchecked(skyjo_game_t *game, skyjo_rules_t rules, uint8_t player_count)
{
    *game = (skyjo_game_t){};
    game->rules = rules;
    game->state = SKYJO_GAME_REVEAL_DISCARD;
    game->draw_pile = skyjo_pile_new(&game->rules);
    game->player_count = player_count;
    game->player_end_index = player_count;
}

/// Construct a new Skyjo game.
static inline skyjo_result_t
skyjo_game_new_with(skyjo_game_t *game, skyjo_rules_t rules, uint8_t player_count)
{
    if (player_count > SKYJO_PLAYER_MAX) return SKYJO_ERROR_TOO_MANY_PLAYERS;
    if (player_count < 2) return SKYJO_ERROR_TOO_FEW_PLAYERS;
    if (rules.hand_row_count < 3) return SKYJO_ERROR_TOO_FEW_ROWS;
    if (rules.hand_column_count < 1) return SKYJO_ERROR_TOO_FEW_COLUMNS;
    if (rules.card_value_count > SKYJO_CARD_VALUE_MAX) return SKYJO_ERROR_TOO_MANY_CARDS;

    // We index into player hands with uint8_t.
    uint16_t finger_count = (uint16_t)rules.hand_row_count * (uint16_t)rules.hand_column_count;
    if (finger_count > SKYJO_FINGER_MAX) return SKYJO_ERROR_TOO_MANY_FINGERS;

    // There must be at least one card in the draw pile once cards are dealt
    // and the discard is revealed.
    uint16_t card_count = skyjo_rules_get_card_count(&rules);
    if (card_count < player_count * finger_count + 3) return SKYJO_ERROR_TOO_MANY_PLAYERS;

    skyjo_game_new_unchecked(game, rules, player_count);
    return SKYJO_OK;
}

/// Construct a new Skyjo game with default rules.
static inline skyjo_result_t
skyjo_game_new(skyjo_game_t *game, uint8_t player_count)
{
    return skyjo_game_new_with(game, SKYJO_RULES, player_count);
}

/// Get the index of the player whose turn it is.
static inline uint8_t
skyjo_game_get_player_index(const skyjo_game_t *game)
{
    return (game->player_start_index + game->turn_index) % game->player_count;
}

/// Get the index of the player with the first highest score.
static inline uint8_t
skyjo_game_get_player_index_with_highest_hand_score(const skyjo_game_t *game)
{
    uint8_t player_index_highest = 0;
    for (uint8_t i = 1; i < game->player_count; ++i)
    {
        int16_t player_highest_score = skyjo_hand_get_score(&game->rules, &game->players[player_index_highest].hand);
        int16_t player_i_score = skyjo_hand_get_score(&game->rules, &game->players[i].hand);
        if (player_i_score > player_highest_score)
        {
            player_index_highest = i;
        }
    }
    return player_index_highest;
}

/// Get the index of the player with the first lowest score.
static inline uint8_t
skyjo_game_get_player_index_with_lowest_hand_score(const skyjo_game_t *game)
{
    uint8_t player_index_lowest = 0;
    for (uint8_t i = 1; i < game->player_count; ++i)
    {
        int16_t player_lowest_score = skyjo_hand_get_score(&game->rules, &game->players[player_index_lowest].hand);
        int16_t player_i_score = skyjo_hand_get_score(&game->rules, &game->players[i].hand);
        if (player_i_score < player_lowest_score)
        {
            player_index_lowest = i;
        }
    }
    return player_index_lowest;
}

/// Check whether the current player is taking their last turn of the round.
static inline bool
skyjo_game_is_round_ending(const skyjo_game_t *game)
{
    return game->player_end_index < game->player_count;
}

/// Check whether all cards are cleared or revealed.
static inline bool
skyjo_game_is_round_ended(const skyjo_game_t *game)
{
    for (uint8_t i = 0; i < game->player_count; ++i)
    {
        if (!skyjo_hand_is_revealed(&game->rules, &game->players[i].hand))
        {
            return false;
        }
    }
    return true;
}

/// Get the pile to draw hidden cards from.
static inline skyjo_pile_t *
skyjo_game_get_reveal_pile(skyjo_game_t *game)
{
    // The hidden pile is only populated once the discards are shuffled for
    // the first time (this only happens when all cards in the draw pile are
    // accounted for by hidden cards in player hands). Without this mitigation,
    // we would be shuffling hidden cards back into the deck (in this scenario,
    // counting cards yields significant information).
    return game->hidden_pile_is_set ? &game->hidden_pile : &game->draw_pile;
}

/// Reveal the first discard after "dealing" each player their hand without validation.
static inline void
skyjo_game_reveal_discard_unchecked(skyjo_game_t *game, uint8_t card_value_index)
{
    // Draw the card from the all available cards.
    skyjo_pile_draw_unchecked(&game->draw_pile, card_value_index);

    // Set the discard card.
    game->discard_card_value_index = card_value_index;

    // Transition to revealing cards.
    game->state = SKYJO_GAME_REVEAL_FIRST_CARD;
    game->turn_index = 0;
}

/// Reveal the first discard after "dealing" each player their hand.
static inline skyjo_result_t
skyjo_game_reveal_discard(skyjo_game_t *game, uint8_t card_value_index)
{
    if (game->state != SKYJO_GAME_REVEAL_DISCARD) return SKYJO_ERROR_MUST_REVEAL_DISCARD;
    if (card_value_index >= game->rules.card_value_count) return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
    if (game->draw_pile.card_value_counts[card_value_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;

    skyjo_game_reveal_discard_unchecked(game, card_value_index);
    return SKYJO_OK;
}

/// Reveal the current player's first card without validation.
static inline void
skyjo_game_reveal_first_card_unchecked(skyjo_game_t *game, uint8_t finger_index, uint8_t card_value_index)
{
    // Draw the card from all available cards.
    skyjo_pile_draw_unchecked(&game->draw_pile, card_value_index);

    // Set the selected finger to the revealed card.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_hand_reveal_unchecked(&game->rules, &game->players[player_index].hand, finger_index, card_value_index);

    // Transition into revealing the second card if each player has gone.
    game->turn_index += 1;
    if (game->turn_index == game->player_count)
    {
        game->state = SKYJO_GAME_REVEAL_SECOND_CARD;
        game->turn_index = 0;
    }
}

/// Reveal the current player's first card.
static inline skyjo_result_t
skyjo_game_reveal_first_card(skyjo_game_t *game, uint8_t finger_index, uint8_t card_value_index)
{
    if (game->state != SKYJO_GAME_REVEAL_FIRST_CARD) return SKYJO_ERROR_MUST_REVEAL_FIRST_CARD;
    if (finger_index >= skyjo_rules_get_finger_count(&game->rules)) return SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS;
    if (card_value_index >= game->rules.card_value_count) return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
    if (game->draw_pile.card_value_counts[card_value_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;

    skyjo_game_reveal_first_card_unchecked(game, finger_index, card_value_index);
    return SKYJO_OK;
}

/// Reveal the current player's second card without validating.
static inline void
skyjo_game_reveal_second_card_unchecked(skyjo_game_t *game, uint8_t finger_index, uint8_t card_value_index)
{
    // Draw the card from all available cards.
    skyjo_pile_draw_unchecked(&game->draw_pile, card_value_index);

    // Set the selected finger to the revealed card.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_hand_reveal_unchecked(&game->rules, &game->players[player_index].hand, finger_index, card_value_index);

    // Transition into the first turn if each player has gone.
    game->turn_index += 1;
    if (game->turn_index == game->player_count)
    {
        game->turn_index = 0;
        game->state = SKYJO_GAME_DRAW_OR_TAKE_DISCARD;

        // On the first round, choose the first player to go by highest sum.
        if (game->round_index == 0)
        {
            game->player_start_index = skyjo_game_get_player_index_with_highest_hand_score(game);
        }
    }
}

/// Reveal the current player's second card.
static inline skyjo_result_t
skyjo_game_reveal_second_card(skyjo_game_t *game, uint8_t finger_index, uint8_t card_value_index)
{
    if (game->state != SKYJO_GAME_REVEAL_SECOND_CARD) return SKYJO_ERROR_MUST_REVEAL_SECOND_CARD;
    if (finger_index >= skyjo_rules_get_finger_count(&game->rules)) return SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS;
    if (card_value_index >= game->rules.card_value_count) return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
    if (game->draw_pile.card_value_counts[card_value_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;

    // The player may not choose a card that's already revealed.
    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_revealed(game->players[player_index].hand.fingers[finger_index]))
        return SKYJO_ERROR_FINGER_IS_REVEALED;

    skyjo_game_reveal_second_card_unchecked(game, finger_index, card_value_index);
    return SKYJO_OK;
}

/// Start the current player's turn by drawing a card without validating.
static inline void
skyjo_game_draw_card_unchecked(skyjo_game_t *game, uint8_t card_value_index)
{
    // Draw the card from all non-hidden cards.
    skyjo_pile_draw_unchecked(&game->draw_pile, card_value_index);

    // If the draw pile is empty and we've already set aside the hidden
    // pile, cycle the discard pile back into the draw pile.
    if (game->hidden_pile_is_set)
    {
        if (skyjo_pile_is_empty(&game->rules, &game->draw_pile))
        {
            game->draw_pile = game->discard_pile;
            game->discard_pile = (skyjo_pile_t){};
        }
    }
    else
    {
        uint16_t draw_pile_count = skyjo_pile_get_count(&game->rules, &game->draw_pile);
        uint16_t hidden_finger_count = 0;
        for (uint8_t i = 0; i < game->player_count; ++i)
        {
            hidden_finger_count += skyjo_hand_get_count_hidden(&game->rules, &game->players[i].hand);
        }

        // Check if the hidden fingers account for the remainder of the draw
        // pile. If so, set it aside as the hidden pile and shuffle.
        if (draw_pile_count == hidden_finger_count)
        {
            game->hidden_pile = game->draw_pile;
            game->draw_pile = game->discard_pile;
            game->discard_pile = (skyjo_pile_t){};
            game->hidden_pile_is_set = true;
        }
    }

    // Set the game's drawn card.
    game->draw_card_value_index = card_value_index;

    // Transition.
    game->state = SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;
}

/// Start the current player's turn by drawing a card.
static inline skyjo_result_t
skyjo_game_draw_card(skyjo_game_t *game, uint8_t card_value_index)
{
    if (game->state != SKYJO_GAME_DRAW_OR_TAKE_DISCARD) return SKYJO_ERROR_MUST_DRAW_OR_TAKE_DISCARD;
    if (card_value_index >= game->rules.card_value_count) return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
    if (game->draw_pile.card_value_counts[card_value_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;

    skyjo_game_draw_card_unchecked(game, card_value_index);
    return SKYJO_OK;
}

/// Start the current player's turn taking the discard without validating.
static inline void
skyjo_game_take_discard_unchecked(skyjo_game_t *game)
{
    game->state = SKYJO_GAME_REPLACE_WITH_DISCARD;
}

/// Start the current player's turn taking the discard.
static inline skyjo_result_t
skyjo_game_take_discard(skyjo_game_t *game)
{
    if (game->state != SKYJO_GAME_DRAW_OR_TAKE_DISCARD) return SKYJO_ERROR_MUST_DRAW_OR_TAKE_DISCARD;

    skyjo_game_take_discard_unchecked(game);
    return SKYJO_OK;
}

/// Finish the current player's turn by discarding the draw and revealing a card without validating.
static inline void
skyjo_game_discard_draw_and_reveal_unchecked(
    skyjo_game_t *game,
    uint8_t finger_index,
    uint8_t revealed_card_value_index)
{
    // Draw the revealed card from remaining hidden cards.
    skyjo_pile_t *reveal_pile = skyjo_game_get_reveal_pile(game);
    skyjo_pile_draw_unchecked(reveal_pile, revealed_card_value_index);

    // Discard the top of the discard pile.
    skyjo_pile_discard_unchecked(&game->discard_pile, game->discard_card_value_index);

    // Put the drawn card on the top of the discard pile.
    game->discard_card_value_index = game->draw_card_value_index;

    // Set the selected finger to the revealed card.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_hand_reveal_unchecked(
        &game->rules,
        &game->players[player_index].hand,
        finger_index,
        revealed_card_value_index);

    // Update the turn index where a card was revealed.
    game->players[player_index].turn_count_last_revealed = game->turn_index / game->player_count + 1;

    // If the reveal cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (skyjo_finger_is_cleared(game->players[player_index].hand.fingers[finger_index]))
    {
        skyjo_pile_discard_unchecked(&game->discard_pile, game->discard_card_value_index);
        skyjo_pile_discard_many_unchecked(
            &game->discard_pile,
            revealed_card_value_index,
            game->rules.hand_row_count - 1);
        game->discard_card_value_index = revealed_card_value_index;
    }

    // Check if we need to end the game.
    if (!skyjo_game_is_round_ending(game) && skyjo_hand_is_revealed(&game->rules, &game->players[player_index].hand))
    {
        game->player_end_index = player_index;
    }

    // If we're ending a round and have reached the final turn, transition into
    // revealing remaining hidden cards and scoring. Otherwise, start the next turn.
    game->turn_index += 1;
    player_index = skyjo_game_get_player_index(game);
    if (player_index == game->player_end_index)
    {
        game->state = SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND;
        do
        {
            if (!skyjo_hand_is_revealed(&game->rules, &game->players[player_index].hand))
            {
                game->state = SKYJO_GAME_REVEAL_HIDDEN_CARDS;
                break;
            }
            game->turn_index += 1;
            player_index = skyjo_game_get_player_index(game);
        } while (player_index != game->player_end_index);
    }
    else
    {
        game->state = SKYJO_GAME_DRAW_OR_TAKE_DISCARD;
    }
}

/// Finish the current player's turn by discarding the draw and revealing a card.
static inline skyjo_result_t
skyjo_game_discard_draw_and_reveal(skyjo_game_t *game, uint8_t finger_index, uint8_t revealed_card_value_index)
{
    if (game->state != SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW)
        return SKYJO_ERROR_MUST_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;
    if (finger_index >= skyjo_rules_get_finger_count(&game->rules)) return SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS;
    if (revealed_card_value_index >= game->rules.card_value_count) return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;

    skyjo_pile_t *reveal_pile = skyjo_game_get_reveal_pile(game);
    if (reveal_pile->card_value_counts[revealed_card_value_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;

    // Card must be hidden (check explicitly for the error message).
    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_revealed(game->players[player_index].hand.fingers[finger_index]))
        return SKYJO_ERROR_FINGER_IS_REVEALED;
    if (skyjo_finger_is_cleared(game->players[player_index].hand.fingers[finger_index]))
        return SKYJO_ERROR_FINGER_IS_CLEARED;

    // Would be nice to speculatively check the clear, but it's a pain.
    skyjo_game_discard_draw_and_reveal_unchecked(game, finger_index, revealed_card_value_index);
    return SKYJO_OK;
}

/// Finish the current player's turn by replacing and discarding a finger with the draw without validating.
static inline void
skyjo_game_replace_with_draw_unchecked(skyjo_game_t *game, uint8_t finger_index, uint8_t replaced_card_value_index)
{
    // Record the previous card, if set.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_finger_t finger = game->players[player_index].hand.fingers[finger_index];

    // If the finger was already revealed, we'll discard it. Otherwise, we need
    // to draw a card for the reveal to then discard.
    if (skyjo_finger_is_hidden(game->players[player_index].hand.fingers[finger_index]))
    {
        skyjo_pile_t *reveal_pile = skyjo_game_get_reveal_pile(game);
        skyjo_pile_draw_unchecked(reveal_pile, replaced_card_value_index);

        // Update the turn index where a card was revealed.
        game->players[player_index].turn_count_last_revealed = game->turn_index / game->player_count + 1;
    }
    else
    {
        replaced_card_value_index = finger.card_value_index;
    }

    // Set the selected finger to the drawn card.
    uint8_t draw_card_value_index = game->draw_card_value_index;
    skyjo_hand_reveal_unchecked(&game->rules, &game->players[player_index].hand, finger_index, draw_card_value_index);

    // Discard the top of the discard pile.
    skyjo_pile_discard_unchecked(&game->discard_pile, game->discard_card_value_index);
    game->discard_card_value_index = replaced_card_value_index;

    // If the replace cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (skyjo_finger_is_cleared(game->players[player_index].hand.fingers[finger_index]))
    {
        skyjo_pile_discard_unchecked(&game->discard_pile, game->discard_card_value_index);
        skyjo_pile_discard_many_unchecked(&game->discard_pile, draw_card_value_index, game->rules.hand_row_count - 1);
        game->discard_card_value_index = draw_card_value_index;
    }

    // Check if we need to end the game.
    if (!skyjo_game_is_round_ending(game) && skyjo_hand_is_revealed(&game->rules, &game->players[player_index].hand))
    {
        game->player_end_index = player_index;
    }

    // If we're ending a round and have reached the final turn, transition into
    // revealing remaining hidden cards and scoring. Otherwise, start the next turn.
    game->turn_index += 1;
    player_index = skyjo_game_get_player_index(game);
    if (player_index == game->player_end_index)
    {
        game->state = SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND;
        do
        {
            if (!skyjo_hand_is_revealed(&game->rules, &game->players[player_index].hand))
            {
                game->state = SKYJO_GAME_REVEAL_HIDDEN_CARDS;
                break;
            }
            game->turn_index += 1;
            player_index = skyjo_game_get_player_index(game);
        } while (player_index != game->player_end_index);
    }
    else
    {
        game->state = SKYJO_GAME_DRAW_OR_TAKE_DISCARD;
    }
}

/// Finish the current player's turn by replacing and discarding a finger with the draw.
static inline skyjo_result_t
skyjo_game_replace_with_draw(skyjo_game_t *game, uint8_t finger_index, uint8_t replaced_card_value_index)
{
    if (game->state != SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW)
        return SKYJO_ERROR_MUST_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;
    if (finger_index >= skyjo_rules_get_finger_count(&game->rules)) return SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS;

    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_cleared(game->players[player_index].hand.fingers[finger_index]))
        return SKYJO_ERROR_FINGER_IS_CLEARED;

    // Only validate the replaced card if we use it.
    if (skyjo_finger_is_hidden(game->players[player_index].hand.fingers[finger_index]))
    {
        if (replaced_card_value_index >= game->rules.card_value_count)
            return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
        const skyjo_pile_t *reveal_pile = skyjo_game_get_reveal_pile(game);
        if (reveal_pile->card_value_counts[replaced_card_value_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    }

    skyjo_game_replace_with_draw_unchecked(game, finger_index, replaced_card_value_index);
    return SKYJO_OK;
}

/// Take the current player's turn by replacing a card with the current discard without validating.
static inline void
skyjo_game_replace_with_discard_unchecked(skyjo_game_t *game, uint8_t finger_index, uint8_t replaced_card_value_index)
{
    // Record the previous card, if set.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_finger_t finger = game->players[player_index].hand.fingers[finger_index];

    // If the finger was already revealed, we'll discard it. Otherwise, we need
    // to draw a card for the reveal to then discard.
    if (skyjo_finger_is_hidden(game->players[player_index].hand.fingers[finger_index]))
    {
        skyjo_pile_t *reveal_pile = skyjo_game_get_reveal_pile(game);
        skyjo_pile_draw_unchecked(reveal_pile, replaced_card_value_index);

        // Update the turn index where a card was revealed.
        game->players[player_index].turn_count_last_revealed = game->turn_index / game->player_count + 1;
    }
    else
    {
        replaced_card_value_index = finger.card_value_index;
    }

    // Set the selected finger to the drawn card.
    uint8_t discard_card_value_index = game->discard_card_value_index;
    skyjo_hand_reveal_unchecked(
        &game->rules,
        &game->players[player_index].hand,
        finger_index,
        discard_card_value_index);

    // Discard the replaced card.
    game->discard_card_value_index = replaced_card_value_index;

    // If the reveal cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (skyjo_finger_is_cleared(game->players[player_index].hand.fingers[finger_index]))
    {
        skyjo_pile_discard_unchecked(&game->discard_pile, game->discard_card_value_index);
        skyjo_pile_discard_many_unchecked(
            &game->discard_pile,
            discard_card_value_index,
            game->rules.hand_row_count - 1);
        game->discard_card_value_index = discard_card_value_index;
    }

    // Check if we need to end the game.
    if (!skyjo_game_is_round_ending(game) && skyjo_hand_is_revealed(&game->rules, &game->players[player_index].hand))
    {
        game->player_end_index = player_index;
    }

    // If we're ending a round and have reached the final turn, transition into
    // revealing remaining hidden cards and scoring. Otherwise, start the next turn.
    game->turn_index += 1;
    player_index = skyjo_game_get_player_index(game);
    if (player_index == game->player_end_index)
    {
        game->state = SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND;
        do
        {
            if (!skyjo_hand_is_revealed(&game->rules, &game->players[player_index].hand))
            {
                game->state = SKYJO_GAME_REVEAL_HIDDEN_CARDS;
                break;
            }
            game->turn_index += 1;
            player_index = skyjo_game_get_player_index(game);
        } while (player_index != game->player_end_index);
    }
    else
    {
        game->state = SKYJO_GAME_DRAW_OR_TAKE_DISCARD;
    }
}

/// Take the current player's turn by replacing a card with the current discard.
static inline skyjo_result_t
skyjo_game_replace_with_discard(skyjo_game_t *game, uint8_t finger_index, uint8_t replaced_card_value_index)
{
    if (game->state != SKYJO_GAME_REPLACE_WITH_DISCARD) return SKYJO_ERROR_MUST_REPLACE_WITH_DISCARD;
    if (finger_index >= skyjo_rules_get_finger_count(&game->rules)) return SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS;

    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_cleared(game->players[player_index].hand.fingers[finger_index]))
        return SKYJO_ERROR_FINGER_IS_CLEARED;

    // Only validate the replaced card if we use it.
    if (skyjo_finger_is_hidden(game->players[player_index].hand.fingers[finger_index]))
    {
        if (replaced_card_value_index >= game->rules.card_value_count)
            return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;
        const skyjo_pile_t *reveal_pile = skyjo_game_get_reveal_pile(game);
        if (reveal_pile->card_value_counts[replaced_card_value_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    }

    skyjo_game_replace_with_discard_unchecked(game, finger_index, replaced_card_value_index);
    return SKYJO_OK;
}

/// Reveal a hidden card after the final turn without validating.
static inline void
skyjo_game_reveal_hidden_card_unchecked(skyjo_game_t *game, uint8_t finger_index, uint8_t revealed_card_value_index)
{
    // Draw the revealed card from remaining hidden cards.
    skyjo_pile_t *reveal_pile = skyjo_game_get_reveal_pile(game);
    skyjo_pile_draw_unchecked(reveal_pile, revealed_card_value_index);

    // Set the selected finger to the revealed card.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_hand_reveal_unchecked(
        &game->rules,
        &game->players[player_index].hand,
        finger_index,
        revealed_card_value_index);

    // If the reveal cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (skyjo_finger_is_cleared(game->players[player_index].hand.fingers[finger_index]))
    {
        skyjo_pile_discard_unchecked(&game->discard_pile, game->discard_card_value_index);
        skyjo_pile_discard_many_unchecked(
            &game->discard_pile,
            revealed_card_value_index,
            game->rules.hand_row_count - 1);
        game->discard_card_value_index = revealed_card_value_index;
    }

    // If we're ending a round and have reached the final turn, transition into
    // revealing remaining hidden cards and scoring. Otherwise, start the next turn.
    game->state = SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND;
    do
    {
        if (!skyjo_hand_is_revealed(&game->rules, &game->players[player_index].hand))
        {
            game->state = SKYJO_GAME_REVEAL_HIDDEN_CARDS;
            break;
        }
        game->turn_index += 1;
        player_index = skyjo_game_get_player_index(game);
    } while (player_index != game->player_end_index);
}

/// Reveal a hidden card after the final turn.
static inline skyjo_result_t
skyjo_game_reveal_hidden_card(skyjo_game_t *game, uint8_t finger_index, uint8_t revealed_card_value_index)
{
    if (game->state != SKYJO_GAME_REVEAL_HIDDEN_CARDS) return SKYJO_ERROR_MUST_REVEAL_HIDDEN_CARDS;
    if (!skyjo_game_is_round_ending(game)) return SKYJO_ERROR_GAME_IS_ILLEGAL;
    if (finger_index >= skyjo_rules_get_finger_count(&game->rules)) return SKYJO_ERROR_FINGER_INDEX_OUT_OF_BOUNDS;
    if (revealed_card_value_index >= game->rules.card_value_count) return SKYJO_ERROR_CARD_VALUE_INDEX_OUT_OF_BOUNDS;

    skyjo_pile_t *reveal_pile = skyjo_game_get_reveal_pile(game);
    if (reveal_pile->card_value_counts[revealed_card_value_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;

    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_revealed(game->players[player_index].hand.fingers[finger_index]))
        return SKYJO_ERROR_FINGER_IS_REVEALED;
    if (skyjo_finger_is_cleared(game->players[player_index].hand.fingers[finger_index]))
        return SKYJO_ERROR_FINGER_IS_CLEARED;

    skyjo_game_reveal_hidden_card_unchecked(game, finger_index, revealed_card_value_index);
    return SKYJO_OK;
}

/// Calculate all player scores and begin the next round without validating.
static inline void
skyjo_game_score_and_deal_next_round_unchecked(skyjo_game_t *game)
{
    int16_t player_end_hand_score = skyjo_hand_get_score(&game->rules, &game->players[game->player_end_index].hand);
    int16_t player_end_hand_score_multiplier = 1;

    // Add all scores except for the player who ended the round. If any hand
    // scores were lower than theirs, multiply their received score by 2.
    for (uint8_t i = 0; i < game->player_count; ++i)
    {
        if (i != game->player_end_index)
        {
            int16_t player_hand_score = skyjo_hand_get_score(&game->rules, &game->players[i].hand);
            game->players[i].score += player_hand_score;
            if (player_end_hand_score > 0 && player_hand_score <= player_end_hand_score)
            {
                player_end_hand_score_multiplier = 2;
            }
        }
    }
    game->players[game->player_end_index].score += player_end_hand_score * player_end_hand_score_multiplier;

    // Reset the game for the next round.
    game->round_index += 1;
    game->turn_index = 0;
    game->state = SKYJO_GAME_REVEAL_DISCARD;
    game->draw_pile = skyjo_pile_new(&game->rules);
    game->discard_pile = (skyjo_pile_t){};
    game->hidden_pile = (skyjo_pile_t){};
    game->hidden_pile_is_set = false;
    game->player_start_index = game->player_end_index;
    game->player_end_index = game->player_count;
    for (uint8_t i = 0; i < game->player_count; ++i)
    {
        game->players[i].hand = (skyjo_hand_t){};
        game->players[i].turn_count_last_revealed = 0;
    }
}

/// Calculate all player scores and begin the next round.
static inline skyjo_result_t
skyjo_game_score_and_deal_next_round(skyjo_game_t *game)
{
    if (game->state != SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND) return SKYJO_ERROR_MUST_SCORE_AND_DEAL_NEXT_ROUND;
    if (!skyjo_game_is_round_ending(game) || !skyjo_game_is_round_ended(game)) return SKYJO_ERROR_GAME_IS_ILLEGAL;

    skyjo_game_score_and_deal_next_round_unchecked(game);
    return SKYJO_OK;
}
