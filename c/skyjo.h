#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#ifndef SKYJO_CARD_VALUES
#define SKYJO_CARD_VALUES -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
#endif

#ifndef SKYJO_CARD_COUNTS
#define SKYJO_CARD_COUNTS 5, 10, 15, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10
#endif

#ifndef SKYJO_ROW_COUNT
#define SKYJO_ROW_COUNT 3
#endif

#ifndef SKYJO_COLUMN_COUNT
#define SKYJO_COLUMN_COUNT 4
#endif

#ifndef SKYJO_PLAYER_MAX
#define SKYJO_PLAYER_MAX 8
#endif

#define SKYJO_FINGER_COUNT (SKYJO_ROW_COUNT * SKYJO_COLUMN_COUNT)
#define SKYJO_CARD_VALUE_COUNT (sizeof((int16_t[]){SKYJO_CARD_VALUES}) / sizeof(int16_t))
#define SKYJO_CARD_COUNT_COUNT (sizeof((uint8_t[]){SKYJO_CARD_COUNTS}) / sizeof(uint8_t))

static_assert(SKYJO_CARD_VALUE_COUNT == SKYJO_CARD_COUNT_COUNT, "values must correspond to counts");
static_assert(SKYJO_CARD_VALUE_COUNT <= (UINT8_MAX >> 2), "decks must have 63 or fewer unique cards");
static_assert(SKYJO_ROW_COUNT >= 3, "hands must have three or more rows (to prevent clearing during reveal)");
static_assert(SKYJO_COLUMN_COUNT >= 1, "hands must have at least one column");
static_assert(SKYJO_FINGER_COUNT <= UINT8_MAX, "hands must have 255 or fewer cards");
static_assert(SKYJO_PLAYER_MAX >= 2, "games must have at least two players");
static_assert(SKYJO_PLAYER_MAX <= UINT8_MAX, "games must have 255 or fewer players");

// MARK: Error

typedef enum skyjo_error_t : uint8_t {
    SKYJO_OK = 0,
    SKYJO_ERROR_MUST_REVEAL_DISCARD = 1,
    SKYJO_ERROR_MUST_REVEAL_FIRST_CARD = 2,
    SKYJO_ERROR_MUST_REVEAL_SECOND_CARD = 3,
    SKYJO_ERROR_MUST_DRAW_OR_REPLACE_WITH_DISCARD = 4,
    SKYJO_ERROR_MUST_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW = 5,
    SKYJO_ERROR_MUST_REVEAL_HIDDEN_CARDS = 6,
    SKYJO_ERROR_FINGER_IS_REVEALED = 7,
    SKYJO_ERROR_FINGER_IS_CLEARED = 8,
    SKYJO_ERROR_DRAW_IS_EXAUSTED = 9,
    SKYJO_ERROR_TOO_MANY_PLAYERS = 10,
    SKYJO_ERROR_TOO_FEW_PLAYERS = 11,
} skyjo_error_t;

// MARK: Card

static inline int16_t skyjo_card_get_value(uint8_t card_index) {
    static const int16_t card_values[] = {SKYJO_CARD_VALUES};
    return card_values[card_index];
}

// MARK: Pile

static inline bool skyjo_pile_is_empty(const uint8_t* pile) {
    for (uint8_t i = 0; i < SKYJO_CARD_VALUE_COUNT; ++i) {
        if (pile[i] > 0) {
            return false;
        }
    }
    return true;
}

static inline uint16_t skyjo_pile_get_count(const uint8_t* pile) {
    uint16_t count = 0;
    for (uint8_t i = 0; i < SKYJO_CARD_VALUE_COUNT; ++i) {
        count += pile[i];
    }
    return count;
}

static inline void skyjo_pile_swap(uint8_t* a, uint8_t* b) {
    for (uint8_t i = 0; i < SKYJO_CARD_VALUE_COUNT; ++i) {
        uint8_t c = a[i];
        a[i] = b[i];
        b[i] = c;
    }
}

static inline void skyjo_pile_draw_unchecked(uint8_t* pile, uint8_t card_index) {
    pile[card_index] -= 1;
}

static inline skyjo_error_t skyjo_pile_draw(uint8_t* pile, uint8_t card_index) {
    if (pile[card_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    skyjo_pile_draw_unchecked(pile, card_index);
    return SKYJO_OK;
}

static inline void skyjo_pile_discard_unchecked(uint8_t* pile, uint8_t card_index) {
    pile[card_index] += 1;
}

static inline skyjo_error_t skyjo_pile_discard(uint8_t* pile, uint8_t card_index) {
    skyjo_pile_discard_unchecked(pile, card_index);
    return SKYJO_OK;
}

// MARK: Finger

typedef enum skyjo_finger_state_t : uint8_t {
    SKYJO_FINGER_HIDDEN = 0,
    SKYJO_FINGER_REVEALED = 1,
    SKYJO_FINGER_CLEARED = 2,
} skyjo_finger_state_t;

typedef struct skyjo_finger_t {
    skyjo_finger_state_t state: 2;
    uint8_t card_index: 6;
} skyjo_finger_t;

static inline int16_t skyjo_finger_get_value(skyjo_finger_t finger) {
    return skyjo_card_get_value(finger.card_index);
}

static inline skyjo_finger_t skyjo_finger_hidden() {
    return (skyjo_finger_t){.state = SKYJO_FINGER_HIDDEN, .card_index = -1};
}

static inline skyjo_finger_t skyjo_finger_revealed(uint8_t card_index) {
    return (skyjo_finger_t){.state = SKYJO_FINGER_REVEALED, .card_index = card_index};
}

static inline skyjo_finger_t skyjo_finger_cleared() {
    return (skyjo_finger_t){.state = SKYJO_FINGER_CLEARED, .card_index = -1};
}

static inline bool skyjo_finger_is_hidden(skyjo_finger_t finger) {
    return finger.state == SKYJO_FINGER_HIDDEN;
}

static inline bool skyjo_finger_is_revealed(skyjo_finger_t finger) {
    return finger.state == SKYJO_FINGER_REVEALED;
}

static inline bool skyjo_finger_is_cleared(skyjo_finger_t finger) {
    return finger.state == SKYJO_FINGER_CLEARED;
}

// MARK: Hand

static inline bool skyjo_hand_is_revealed(const skyjo_finger_t* hand) {
    for (uint8_t i = 0; i < SKYJO_FINGER_COUNT; ++i) {
        if (skyjo_finger_is_hidden(hand[i])) {
            return false;
        }
    }
    return true;
}

static inline int16_t skyjo_hand_get_score(const skyjo_finger_t* hand) {
    int16_t score = 0;
    for (uint8_t i = 0; i < SKYJO_FINGER_COUNT; ++i) {
        if (skyjo_finger_is_revealed(hand[i])) {
            score += skyjo_finger_get_value(hand[i]);
        }
    }
    return score;
}

static inline uint8_t skyjo_hand_get_count_hidden(const skyjo_finger_t* hand) {
    uint8_t count = 0;
    for (uint8_t i = 0; i < SKYJO_FINGER_COUNT; ++i) {
        if (skyjo_finger_is_hidden(hand[i])) {
            count += 1;
        }
    }
    return count;
}

static inline uint8_t skyjo_hand_get_count_revealed(const skyjo_finger_t* hand) {
    uint8_t count = 0;
    for (uint8_t i = 0; i < SKYJO_FINGER_COUNT; ++i) {
        if (skyjo_finger_is_revealed(hand[i])) {
            count += 1;
        }
    }
    return count;
}

static inline uint8_t skyjo_hand_get_count_cleared(const skyjo_finger_t* hand) {
    uint8_t count = 0;
    for (uint8_t i = 0; i < SKYJO_FINGER_COUNT; ++i) {
        if (skyjo_finger_is_cleared(hand[i])) {
            count += 1;
        }
    }
    return count;
}

static inline void skyjo_hand_reveal_unchecked(skyjo_finger_t* hand, uint8_t finger_index, uint8_t card_index) {
    hand[finger_index] = skyjo_finger_revealed(card_index);

    // Clear the column if all card indices are the same.
    uint8_t column_start = (finger_index / SKYJO_ROW_COUNT) * SKYJO_ROW_COUNT;
    uint8_t column_end = column_start + SKYJO_ROW_COUNT;
    for (uint8_t i = column_start; i < column_end; ++i) {
        if (hand[i].card_index != card_index) {
            break;
        } else if (i + 1 == column_end) {
            for (uint8_t i = column_start; i < column_end; ++i) {
                hand[i] = skyjo_finger_cleared();
            }
        }
    }
}

static inline skyjo_error_t skyjo_hand_reveal(skyjo_finger_t* hand, uint8_t finger_index, uint8_t card_index) {
    if (skyjo_finger_is_cleared(hand[finger_index])) return SKYJO_ERROR_FINGER_IS_CLEARED;
    skyjo_hand_reveal_unchecked(hand, finger_index, card_index);
    return SKYJO_OK;
}

static inline void skyjo_hand_hide_unchecked(skyjo_finger_t* hand, uint8_t finger_index) {
    hand[finger_index] = skyjo_finger_hidden();
}

static inline skyjo_error_t skyjo_hand_hide(skyjo_finger_t* hand, uint8_t finger_index) {
    skyjo_hand_hide_unchecked(hand, finger_index);
    return SKYJO_OK;
}

// MARK: Player

typedef struct skyjo_player_t {
    int16_t score;
    skyjo_finger_t hand[SKYJO_FINGER_COUNT];
} skyjo_player_t;

static inline void skyjo_player_new(skyjo_player_t* player) {
    *player = (skyjo_player_t){.score = 0};
    for (uint8_t i = 0; i < SKYJO_FINGER_COUNT; ++i) {
        player->hand[i] = skyjo_finger_hidden();
    }
}

// MARK: Game

typedef enum skyjo_game_state_t : uint8_t {
    SKYJO_GAME_REVEAL_DISCARD = 0,
    SKYJO_GAME_REVEAL_FIRST_CARD = 1,
    SKYJO_GAME_REVEAL_SECOND_CARD = 2,
    SKYJO_GAME_DRAW_OR_REPLACE_WITH_DISCARD = 3,
    SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW = 4,
    SKYJO_GAME_REVEAL_HIDDEN_CARDS = 5,
} skyjo_game_state_t;

typedef struct skyjo_game_t {
    uint32_t round_index;
    uint32_t turn_index;
    skyjo_game_state_t state;
    uint8_t draw_pile[SKYJO_CARD_VALUE_COUNT];
    uint8_t draw_card_index;
    uint8_t discard_pile[SKYJO_CARD_VALUE_COUNT];
    uint8_t discard_card_index;
    uint8_t hidden_pile[SKYJO_CARD_VALUE_COUNT];
    bool hidden_pile_is_set;
    uint8_t player_count;
    uint8_t player_start_index;
    uint8_t player_end_index;
    skyjo_player_t players[SKYJO_PLAYER_MAX];
} skyjo_game_t;

static inline void skyjo_game_new_unchecked(skyjo_game_t* game, uint8_t player_count) {
    *game = (skyjo_game_t){
        .round_index = 0,
        .turn_index = 0,
        .state = SKYJO_GAME_REVEAL_DISCARD,
        .draw_pile = {SKYJO_CARD_COUNTS},
        .draw_card_index = -1,
        .discard_pile = {},
        .discard_card_index = -1,
        .hidden_pile = {},
        .hidden_pile_is_set = false,
        .player_count = player_count,
        .player_start_index = 0,
        .player_end_index = player_count,
        .players = {},
    };
    for (uint8_t i = 0; i < player_count; ++i) {
        skyjo_player_new(&game->players[i]);
    }
}

static inline skyjo_error_t skyjo_game_new(skyjo_game_t* game, uint8_t player_count) {
    if (player_count > SKYJO_PLAYER_MAX) return SKYJO_ERROR_TOO_MANY_PLAYERS;
    if (player_count < 2) return SKYJO_ERROR_TOO_FEW_PLAYERS;
    uint8_t draw_pile[] = {SKYJO_CARD_COUNTS};
    if (skyjo_pile_get_count(draw_pile) < player_count * SKYJO_FINGER_COUNT + 3) return SKYJO_ERROR_TOO_MANY_PLAYERS;
    skyjo_game_new_unchecked(game, player_count);
    return SKYJO_OK;
}

static inline uint8_t skyjo_game_get_player_index(const skyjo_game_t* game) {
    return (game->player_start_index + game->turn_index) % game->player_count;
}

static inline bool skyjo_game_is_ending(const skyjo_game_t* game) {
    return game->player_end_index < game->player_count;
}

static inline uint8_t* skyjo_game_get_reveal_pile(skyjo_game_t* game) {
    return game->hidden_pile_is_set ? game->hidden_pile : game->draw_pile;
}

static inline void skyjo_game_reveal_discard_unchecked(skyjo_game_t* game, uint8_t card_index) {
    // Draw the card from the all available cards.
    skyjo_pile_draw_unchecked(game->draw_pile, card_index);

    // Set the discard card.
    game->discard_card_index = card_index;

    // Transition to revealing cards.
    game->state = SKYJO_GAME_REVEAL_FIRST_CARD;
    game->turn_index = 0;
}

static inline skyjo_error_t skyjo_game_reveal_discard(skyjo_game_t* game, uint8_t card_index) {
    if (game->state != SKYJO_GAME_REVEAL_DISCARD) return SKYJO_ERROR_MUST_REVEAL_DISCARD;
    if (game->draw_pile[card_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    skyjo_game_reveal_discard_unchecked(game, card_index);
    return SKYJO_OK;
}

static inline void skyjo_game_reveal_first_card_unchecked(skyjo_game_t* game, uint8_t finger_index, uint8_t card_index) {
    // Draw the card from all available cards.
    skyjo_pile_draw_unchecked(game->draw_pile, card_index);

    // Set the selected finger to the revealed card.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_hand_reveal_unchecked(game->players[player_index].hand, finger_index, card_index);

    // Transition into revealing the second card if each player has gone.
    game->turn_index += 1;
    if (game->turn_index == game->player_count) {
        game->state = SKYJO_GAME_REVEAL_SECOND_CARD;
        game->turn_index = 0;
    }
}

static inline skyjo_error_t skyjo_game_reveal_first_card(skyjo_game_t* game, uint8_t finger_index, uint8_t card_index) {
    if (game->state != SKYJO_GAME_REVEAL_FIRST_CARD) return SKYJO_ERROR_MUST_REVEAL_FIRST_CARD;
    if (game->draw_pile[card_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_cleared(game->players[player_index].hand[finger_index])) return SKYJO_ERROR_FINGER_IS_CLEARED;
    if (skyjo_finger_is_revealed(game->players[player_index].hand[finger_index])) return SKYJO_ERROR_FINGER_IS_REVEALED;
    skyjo_game_reveal_first_card_unchecked(game, finger_index, card_index);
    return SKYJO_OK;
}

static inline void skyjo_game_reveal_second_card_unchecked(skyjo_game_t* game, uint8_t finger_index, uint8_t card_index) {
    // Draw the card from all available cards.
    skyjo_pile_draw_unchecked(game->draw_pile, card_index);

    // Set the selected finger to the revealed card.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_hand_reveal_unchecked(game->players[player_index].hand, finger_index, card_index);

    // Transition into the first turn if each player has gone.
    game->turn_index += 1;
    if (game->turn_index == game->player_count) {
        game->turn_index = 0;
        game->state = SKYJO_GAME_DRAW_OR_REPLACE_WITH_DISCARD;

        // On the first round, choose the first player to go by highest sum.
        if (game->round_index == 0) {
            game->player_start_index = 0;
            for (uint8_t i = 1; i < game->player_count; ++i) {
                int16_t player_start_score = skyjo_hand_get_score(game->players[game->player_start_index].hand);
                int16_t player_i_score = skyjo_hand_get_score(game->players[i].hand);
                if (player_i_score > player_start_score) {
                    game->player_start_index = i;
                }
            }
        }
    }
}

static inline skyjo_error_t skyjo_game_reveal_second_card(skyjo_game_t* game, uint8_t finger_index, uint8_t card_index) {
    if (game->state != SKYJO_GAME_REVEAL_SECOND_CARD) return SKYJO_ERROR_MUST_REVEAL_SECOND_CARD;
    if (game->draw_pile[card_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_cleared(game->players[player_index].hand[finger_index])) return SKYJO_ERROR_FINGER_IS_CLEARED;
    if (skyjo_finger_is_revealed(game->players[player_index].hand[finger_index])) return SKYJO_ERROR_FINGER_IS_REVEALED;
    skyjo_game_reveal_second_card_unchecked(game, finger_index, card_index);
    return SKYJO_OK;
}

static inline void skyjo_game_draw_card_unchecked(skyjo_game_t* game, uint8_t card_index) {
    // Draw the card from all non-hidden cards.
    skyjo_pile_draw_unchecked(game->draw_pile, card_index);

    // If the draw pile is empty and we've already set aside the hidden
    // pile, cycle the discard pile back into the draw pile.
    if (game->hidden_pile_is_set) {
        if (skyjo_pile_is_empty(game->draw_pile)) {
            skyjo_pile_swap(game->discard_pile, game->draw_pile);
        }
    } else {
        uint16_t draw_pile_count = skyjo_pile_get_count(game->draw_pile);
        uint16_t hidden_finger_count = 0;
        for (uint8_t i = 0; i < game->player_count; ++i) {
            hidden_finger_count += skyjo_hand_get_count_hidden(game->players[i].hand);
        }

        // Check if the hidden fingers account for the remainder of the draw
        // pile. If so, set it aside as the hidden pile and shuffle.
        if (draw_pile_count == hidden_finger_count) {
            skyjo_pile_swap(game->draw_pile, game->hidden_pile);
            skyjo_pile_swap(game->discard_pile, game->draw_pile);
            game->hidden_pile_is_set = true;
        }
    }

    // Set the game's drawn card.
    game->draw_card_index = card_index;

    // Transition.
    game->state = SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;
}

static inline skyjo_error_t skyjo_game_draw_card(skyjo_game_t* game, uint8_t card_index) {
    if (game->state != SKYJO_GAME_DRAW_OR_REPLACE_WITH_DISCARD) return SKYJO_ERROR_MUST_DRAW_OR_REPLACE_WITH_DISCARD;
    if (game->draw_pile[card_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    skyjo_game_draw_card_unchecked(game, card_index);
    return SKYJO_OK;
}

static inline void skyjo_game_discard_draw_and_reveal_unchecked(skyjo_game_t* game, uint8_t finger_index, uint8_t revealed_card_index) {
    // Draw the revealed card from remaining hidden cards.
    uint8_t* reveal_pile = skyjo_game_get_reveal_pile(game);
    skyjo_pile_draw_unchecked(reveal_pile, revealed_card_index);

    // Discard the top of the discard pile.
    game->discard_pile[game->discard_card_index] += 1;

    // Put the drawn card on the top of the discard pile.
    game->discard_card_index = game->draw_card_index;
    game->draw_card_index = -1;

    // Set the selected finger to the revealed card.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_hand_reveal_unchecked(game->players[player_index].hand, finger_index, revealed_card_index);

    // If the reveal cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (skyjo_finger_is_cleared(game->players[player_index].hand[finger_index])) {
        game->discard_pile[game->discard_card_index] += 1;
        game->discard_pile[revealed_card_index] += SKYJO_ROW_COUNT - 1;
        game->discard_card_index = revealed_card_index;
    }

    // Check if we need to end the game.
    if (!skyjo_game_is_ending(game) && skyjo_hand_is_revealed(game->players[player_index].hand)) {
        game->player_end_index = player_index;
    }

    // Transition. If we're finishing the endgame, go to reveal everything.
    game->turn_index += 1;
    if ((player_index + 1) % game->player_count == game->player_end_index) {
        game->state = SKYJO_GAME_REVEAL_HIDDEN_CARDS;
    } else {
        game->state = SKYJO_GAME_DRAW_OR_REPLACE_WITH_DISCARD;
    }
}

static inline skyjo_error_t skyjo_game_discard_draw_and_reveal(skyjo_game_t* game, uint8_t finger_index, uint8_t revealed_card_index) {
    if (game->state != SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW) return SKYJO_ERROR_MUST_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;
    uint8_t* reveal_pile = skyjo_game_get_reveal_pile(game);
    if (reveal_pile[revealed_card_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_revealed(game->players[player_index].hand[finger_index])) return SKYJO_ERROR_FINGER_IS_REVEALED;
    if (skyjo_finger_is_cleared(game->players[player_index].hand[finger_index])) return SKYJO_ERROR_FINGER_IS_CLEARED;
    skyjo_game_discard_draw_and_reveal_unchecked(game, finger_index, revealed_card_index);
    return SKYJO_OK;
}

static inline void skyjo_game_replace_with_draw_unchecked(skyjo_game_t* game, uint8_t finger_index, uint8_t replaced_card_index) {
    // Record the previous card, if set.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_finger_t finger = game->players[player_index].hand[finger_index];

    // If the finger was already revealed, we'll discard it. Otherwise, we need
    // to draw a card for the reveal to then discard.
    if (skyjo_finger_is_hidden(game->players[player_index].hand[finger_index])) {
        uint8_t* reveal_pile = skyjo_game_get_reveal_pile(game);
        skyjo_pile_draw_unchecked(reveal_pile, replaced_card_index);
    } else {
        replaced_card_index = finger.card_index;
    }

    // Set the selected finger to the drawn card.
    uint8_t draw_card_index = game->draw_card_index;
    game->draw_card_index = -1;
    skyjo_hand_reveal_unchecked(game->players[player_index].hand, finger_index, draw_card_index);

    // Discard the top of the discard pile.
    game->discard_pile[game->discard_card_index] += 1;
    game->discard_card_index = replaced_card_index;

    // If the replace cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (skyjo_finger_is_cleared(game->players[player_index].hand[finger_index])) {
        game->discard_pile[game->discard_card_index] += 1;
        game->discard_pile[draw_card_index] += SKYJO_ROW_COUNT - 1;
        game->discard_card_index = draw_card_index;
    }

    // Check if we need to end the game.
    if (!skyjo_game_is_ending(game) && skyjo_hand_is_revealed(game->players[player_index].hand)) {
        game->player_end_index = player_index;
    }

    // Transition. If we're finishing the endgame, go to reveal everything.
    game->turn_index += 1;
    if ((player_index + 1) % game->player_count == game->player_end_index) {
        game->state = SKYJO_GAME_REVEAL_HIDDEN_CARDS;
    } else {
        game->state = SKYJO_GAME_DRAW_OR_REPLACE_WITH_DISCARD;
    }
}

static inline skyjo_error_t skyjo_game_replace_with_draw(skyjo_game_t* game, uint8_t finger_index, uint8_t replaced_card_index) {
    if (game->state != SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW) return SKYJO_ERROR_MUST_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;
    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_hidden(game->players[player_index].hand[finger_index])) {
        const uint8_t* reveal_pile = skyjo_game_get_reveal_pile(game);
        if (reveal_pile[replaced_card_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    }
    if (skyjo_finger_is_cleared(game->players[player_index].hand[finger_index])) return SKYJO_ERROR_FINGER_IS_CLEARED;
    skyjo_game_replace_with_draw_unchecked(game, finger_index, replaced_card_index);
    return SKYJO_OK;
}

static inline void skyjo_game_replace_with_discard_unchecked(skyjo_game_t* game, uint8_t finger_index, uint8_t replaced_card_index) {
    // Record the previous card, if set.
    uint8_t player_index = skyjo_game_get_player_index(game);
    skyjo_finger_t finger = game->players[player_index].hand[finger_index];

    // If the finger was already revealed, we'll discard it. Otherwise, we need
    // to draw a card for the reveal to then discard.
    if (skyjo_finger_is_hidden(game->players[player_index].hand[finger_index])) {
        uint8_t* reveal_pile = skyjo_game_get_reveal_pile(game);
        skyjo_pile_draw_unchecked(reveal_pile, replaced_card_index);
    } else {
        replaced_card_index = finger.card_index;
    }

    // Set the selected finger to the drawn card.
    uint8_t discard_card_index = game->discard_card_index;
    game->discard_card_index = -1;
    skyjo_hand_reveal_unchecked(game->players[player_index].hand, finger_index, discard_card_index);

    // Discard the replaced card.
    game->discard_card_index = replaced_card_index;

    // If the reveal cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (skyjo_finger_is_cleared(game->players[player_index].hand[finger_index])) {
        game->discard_pile[game->discard_card_index] += 1;
        game->discard_pile[discard_card_index] += SKYJO_ROW_COUNT - 1;
        game->discard_card_index = discard_card_index;
    }

    // Check if we need to end the game.
    if (!skyjo_game_is_ending(game) && skyjo_hand_is_revealed(game->players[player_index].hand)) {
        game->player_end_index = player_index;
    }

    // Transition. If we're finishing the endgame, go to reveal everything.
    game->turn_index += 1;
    if ((player_index + 1) % game->player_count == game->player_end_index) {
        game->state = SKYJO_GAME_REVEAL_HIDDEN_CARDS;
    } else {
        game->state = SKYJO_GAME_DRAW_OR_REPLACE_WITH_DISCARD;
    }
}

static inline skyjo_error_t skyjo_game_replace_with_discard(skyjo_game_t* game, uint8_t finger_index, uint8_t replaced_card_index) {
    if (game->state != SKYJO_GAME_DRAW_OR_REPLACE_WITH_DISCARD) return SKYJO_ERROR_MUST_DRAW_OR_REPLACE_WITH_DISCARD;
    uint8_t player_index = skyjo_game_get_player_index(game);
    if (skyjo_finger_is_hidden(game->players[player_index].hand[finger_index])) {
        const uint8_t* reveal_pile = skyjo_game_get_reveal_pile(game);
        if (reveal_pile[replaced_card_index] == 0) return SKYJO_ERROR_DRAW_IS_EXAUSTED;
    }
    if (skyjo_finger_is_cleared(game->players[player_index].hand[finger_index])) return SKYJO_ERROR_FINGER_IS_CLEARED;
    skyjo_game_replace_with_discard_unchecked(game, finger_index, replaced_card_index);
    return SKYJO_OK;
}
