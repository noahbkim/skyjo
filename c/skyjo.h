#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#define CARD_VALUES {-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
#define CARD_COUNTS {5, 10, 15, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10}
#define ROW_COUNT 3
#define COLUMN_COUNT 4
#define PLAYER_MAX 8

#define FINGER_COUNT (ROW_COUNT * COLUMN_COUNT)
#define CARD_COUNT (sizeof((uint8_t[])CARD_COUNTS) / sizeof(uint8_t))

typedef enum error_t: uint8_t {
    OK = 0,
    ERROR_MUST_REVEAL_DISCARD = 1,
    ERROR_MUST_REVEAL_FIRST_CARD = 2,
    ERROR_MUST_REVEAL_SECOND_CARD = 3,
    ERROR_MUST_DRAW_OR_REPLACE_WITH_DISCARD = 4,
    ERROR_MUST_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW = 5,
    ERROR_MUST_REVEAL_HIDDEN_CARDS = 6,
    ERROR_FINGER_REVEALED = 7,
    ERROR_FINGER_CLEARED = 8,
    ERROR_DRAW_EXAUSTED = 9,
    ERROR_TOO_MANY_PLAYERS = 10,
} error_t;

int32_t card_value(uint8_t card_index) {
    return ((int32_t[])CARD_VALUES)[card_index];
}

typedef enum finger_state_t: uint8_t {
    FINGER_HIDDEN = 0,
    FINGER_REVEALED = 1,
    FINGER_CLEARED = 2,
} finger_state_t;

typedef struct finger_t {
    finger_state_t state: 2;
    uint8_t card_index: 6;
} finger_t;

int32_t finger_value(finger_t finger) {
    return card_value(finger.card_index);
}

finger_t finger_hidden() {
    return (finger_t){ .state = FINGER_HIDDEN, .card_index = -1 };
}

finger_t finger_revealed(uint8_t card_index) {
    return (finger_t){ .state = FINGER_REVEALED, .card_index = card_index };
}

finger_t finger_cleared() {
    return (finger_t){ .state = FINGER_CLEARED, .card_index = -1 };
}

bool finger_is_hidden(finger_t finger) {
    return finger.state == FINGER_HIDDEN;
}

bool finger_is_revealed(finger_t finger) {
    return finger.state == FINGER_REVEALED;
}

bool finger_is_cleared(finger_t finger) {
    return finger.state == FINGER_CLEARED;
}

bool hand_is_revealed(const finger_t* hand) {
    for (uint8_t i = 0; i < FINGER_COUNT; ++i) {
        if (finger_is_hidden(hand[i])) {
            return false;
        }
    }
    return true;
}

int16_t hand_score(const finger_t* hand) { 
    int16_t score = 0;
    for (uint8_t i = 0; i < FINGER_COUNT; ++i) {
        if (finger_is_revealed(hand[i])) {
            score += finger_value(hand[i]);
        }
    }
    return score;
}

uint8_t hand_count_hidden(const finger_t* hand) {
    uint8_t count = 0;
    for (uint8_t i = 0; i < FINGER_COUNT; ++i) {
        if (finger_is_hidden(hand[i])) {
            count += 1;
        }
    }
    return count;
}

uint8_t hand_count_revealed(const finger_t* hand) {
    uint8_t count = 0;
    for (uint8_t i = 0; i < FINGER_COUNT; ++i) {
        if (finger_is_revealed(hand[i])) {
            count += 1;
        }
    }
    return count;
}

uint8_t hand_count_cleared(const finger_t* hand) {
    uint8_t count = 0;
    for (uint8_t i = 0; i < FINGER_COUNT; ++i) {
        if (finger_is_cleared(hand[i])) {
            count += 1;
        }
    }
    return count;
}

void hand_reveal(finger_t* hand, uint8_t finger_index, uint8_t card_index) {
    hand[finger_index] = finger_revealed(card_index);

    // Clear the column if all card indices are the same.
    uint8_t column_start = (finger_index / ROW_COUNT) * ROW_COUNT;
    uint8_t column_end = column_start + ROW_COUNT;
    for (uint8_t i = column_start; i < column_end; ++i) {
        if (hand[i].card_index != card_index) {
            break;
        } else if (i + 1 == column_end) {
            for (uint8_t i = column_start; i < column_end; ++i) {
                hand[i] = finger_cleared();
            }
        }
    }
}

void hand_hide(finger_t* hand, uint8_t finger_index) {
    hand[finger_index] = finger_hidden();
}

typedef struct player_t {
    int16_t score;
    finger_t hand[FINGER_COUNT];
} player_t;

void player_new(player_t* player) {
    *player = (player_t) { .score = 0 };
    for (uint8_t i = 0; i < FINGER_COUNT; ++i) {
        player->hand[i] = finger_hidden();
    }
}

typedef enum game_state_t: uint8_t {
    GAME_REVEAL_DISCARD = 0,
    GAME_REVEAL_FIRST_CARD = 1,
    GAME_REVEAL_SECOND_CARD = 2,
    GAME_DRAW_OR_REPLACE_WITH_DISCARD = 3,
    GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW = 4,
    GAME_REVEAL_HIDDEN_CARDS = 5,
} game_state_t;

typedef struct game_t {
    uint32_t round_index;
    uint32_t turn_index;
    game_state_t state;
    uint8_t draw_pile[CARD_COUNT];
    uint8_t draw_card_index;
    uint8_t discard_pile[CARD_COUNT];
    uint8_t discard_card_index;
    uint8_t player_count;
    uint8_t player_start_index;
    uint8_t player_end_index;
    player_t players[PLAYER_MAX];
} game_t;

error_t game_new(game_t* game, uint8_t player_count) {
    if (player_count > PLAYER_MAX) return ERROR_TOO_MANY_PLAYERS;
    *game = (game_t) {
        .round_index = 0,
        .turn_index = 0,
        .state = GAME_REVEAL_DISCARD,
        .draw_pile = CARD_COUNTS,
        .draw_card_index = -1,
        .discard_pile = {},
        .discard_card_index = -1,
        .player_count = player_count,
        .player_start_index = 0,
        .player_end_index = player_count,
        .players = {},
    };
    for (uint8_t i = 0; i < player_count; ++i) {
        player_new(&game->players[i]);
    }
    return OK;
}

uint8_t game_player_index(const game_t* game) {
    return (game->player_start_index + game->turn_index) % game->player_count;
}

bool game_is_ending(const game_t* game) {
    return game->player_end_index < game->player_count;
}

void game_restock_draw_pile_if_empty(game_t* game) {
    for (uint8_t i = 0; i < CARD_COUNT; ++i) {
        if (game->draw_pile[i] > 0) {
            break;
        } else if (i + 1 == CARD_COUNT) {
            for (uint8_t i = 0; i < CARD_COUNT; ++i) {
                game->draw_pile[i] = game->discard_pile[i];
                game->discard_pile[i] = 0;
            }
        }
    }
}

error_t game_reveal_discard(game_t* game, uint8_t card_index) {
    if (game->state != GAME_REVEAL_DISCARD) return ERROR_MUST_REVEAL_DISCARD;

    // Draw the card from the all available cards.
    if (game->draw_pile[card_index] == 0) return ERROR_DRAW_EXAUSTED;
    game->draw_pile[card_index] -= 1;

    // Set the discard card.
    game->discard_card_index = card_index;

    // Transition to revealing cards.
    game->state = GAME_REVEAL_FIRST_CARD;
    game->turn_index = 0;
 
    return OK;
}

error_t game_reveal_first_card(game_t* game, uint8_t finger_index, uint8_t card_index) {
    if (game->state != GAME_REVEAL_FIRST_CARD) return ERROR_MUST_REVEAL_FIRST_CARD;

    // Draw the card from all available cards.
    if (game->draw_pile[card_index] == 0) return ERROR_DRAW_EXAUSTED;
    game->draw_pile[card_index] -= 1;

    // Set the selected finger to the revealed card.
    uint8_t player_index = game_player_index(game);
    hand_reveal(game->players[player_index].hand, finger_index, card_index);

    // Transition into revealing the second card if each player has gone.
    game->turn_index += 1;
    if (game->turn_index == game->player_count) {
        game->state = GAME_REVEAL_SECOND_CARD;
        game->turn_index = 0;
    } 

    return OK;
}

error_t game_reveal_second_card(game_t* game, uint8_t finger_index, uint8_t card_index) {
    if (game->state != GAME_REVEAL_SECOND_CARD) return ERROR_MUST_REVEAL_SECOND_CARD;

    // Check whether the selected card is hidden.
    uint8_t player_index = game_player_index(game);
    if (finger_is_revealed(game->players[player_index].hand[finger_index])) return ERROR_FINGER_REVEALED;

    // Draw the card from all available cards.
    if (game->draw_pile[card_index] == 0) return ERROR_DRAW_EXAUSTED;
    game->draw_pile[card_index] -= 1;

    // Set the selected finger to the revealed card.
    hand_reveal(game->players[player_index].hand, finger_index, card_index);

    // Transition into the first turn if each player has gone.
    game->turn_index += 1;
    if (game->turn_index == game->player_count) {
        game->turn_index = 0;
        game->state = GAME_DRAW_OR_REPLACE_WITH_DISCARD;

        // On the first round, choose the first player to go by highest sum.
        if (game->round_index == 0) {
            game->player_start_index = 0;
            for (uint8_t i = 1; i < game->player_count; ++i) {
                int16_t player_start_score = hand_score(game->players[game->player_start_index].hand);
                int16_t player_i_score = hand_score(game->players[i].hand);
                if (player_i_score > player_start_score) {
                    game->player_start_index = i;
                }
            }
        }
    }

    return OK;
}

error_t game_draw_card(game_t* game, uint8_t card_index) {
    if (game->state != GAME_DRAW_OR_REPLACE_WITH_DISCARD) return ERROR_MUST_DRAW_OR_REPLACE_WITH_DISCARD;

    // Draw the card from all available cards.
    if (game->draw_pile[card_index] == 0) return ERROR_DRAW_EXAUSTED;
    game->draw_pile[card_index] -= 1;

    // Recycle discards if we've exhausted the draw pile.
    game_restock_draw_pile_if_empty(game);

    // Set the game's drawn card.
    game->draw_card_index = card_index;

    // Transition.
    game->state = GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;

    return OK;
}

error_t game_discard_draw_and_reveal(game_t* game, uint8_t finger_index, uint8_t revealed_card_index) {
    if (game->state != GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW) return ERROR_MUST_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;

    // Check whether the selected card is hidden.
    uint8_t player_index = game_player_index(game);
    if (finger_is_revealed(game->players[player_index].hand[finger_index])) return ERROR_FINGER_REVEALED;
    if (finger_is_cleared(game->players[player_index].hand[finger_index])) return ERROR_FINGER_CLEARED;

    // Discard the top of the discard pile.
    game->discard_pile[game->discard_card_index] += 1;

    // Put the drawn card on the top of the discard pile.
    game->discard_card_index = game->draw_card_index;
    game->draw_card_index = -1;

    // Draw the revealed card from all available cards.
    if (game->draw_pile[revealed_card_index] == 0) return ERROR_DRAW_EXAUSTED;
    game->draw_pile[revealed_card_index] -= 1;

    // Recycle discards if we've exhausted the draw pile.
    game_restock_draw_pile_if_empty(game);

    // Set the selected finger to the revealed card.
    hand_reveal(game->players[player_index].hand, finger_index, revealed_card_index);

    // If the reveal cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (finger_is_cleared(game->players[player_index].hand[finger_index])) {
        game->discard_pile[game->discard_card_index] += 1;
        game->discard_pile[revealed_card_index] += 2;
        game->discard_card_index = revealed_card_index;
    }

    // Check if we need to end the game.
    if (!game_is_ending(game) && hand_is_revealed(game->players[player_index].hand)) {
        game->player_end_index = player_index;
    }

    // Transition. If we're finishing the endgame, go to reveal everything.
    game->turn_index += 1;
    if ((player_index + 1) % game->player_count == game->player_end_index) {
        game->state = GAME_REVEAL_HIDDEN_CARDS;
    } else {
        game->state = GAME_DRAW_OR_REPLACE_WITH_DISCARD;
    }

    return OK;
}

error_t game_replace_with_draw(game_t* game, uint8_t finger_index, uint8_t replaced_card_index) {
    if (game->state != GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW) return ERROR_MUST_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;

    // Record the previous card, if set.
    uint8_t player_index = game_player_index(game);
    finger_t finger = game->players[player_index].hand[finger_index];
    if (finger_is_cleared(game->players[player_index].hand[finger_index])) return ERROR_FINGER_CLEARED;

    // Set the selected finger to the drawn card.
    uint8_t draw_card_index = game->draw_card_index;
    game->draw_card_index = -1;
    hand_reveal(game->players[player_index].hand, finger_index, draw_card_index);

    // Discard the top of the discard pile.
    game->discard_pile[game->discard_card_index] += 1;

    // If the finger was already revealed, put that card on the discard pile.
    // Otherwise, use the random draw passed in as an argument.
    if (finger_is_revealed(finger)) {
        game->discard_card_index = finger.card_index;
    } else {        
        // Draw the card from all available cards.
        if (game->draw_pile[replaced_card_index] == 0) return ERROR_DRAW_EXAUSTED;
        game->draw_pile[replaced_card_index] -= 1;

        // Recycle discards if we've exhausted the draw pile.
        game_restock_draw_pile_if_empty(game);

        // Set it to the discard.
        game->discard_card_index = replaced_card_index;
    }

    // If the replace cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (finger_is_cleared(game->players[player_index].hand[finger_index])) {
        game->discard_pile[game->discard_card_index] += 1;
        game->discard_pile[draw_card_index] += 2;
        game->discard_card_index = draw_card_index;
    }

    // Check if we need to end the game.
    if (!game_is_ending(game) && hand_is_revealed(game->players[player_index].hand)) {
        game->player_end_index = player_index;
    }

    // Transition. If we're finishing the endgame, go to reveal everything.
    game->turn_index += 1;
    if ((player_index + 1) % game->player_count == game->player_end_index) {
        game->state = GAME_REVEAL_HIDDEN_CARDS;
    } else {
        game->state = GAME_DRAW_OR_REPLACE_WITH_DISCARD;
    }

    return OK;
}

error_t game_replace_with_discard(game_t* game, uint8_t finger_index, uint8_t replaced_card_index) {
    if (game->state != GAME_DRAW_OR_REPLACE_WITH_DISCARD) return ERROR_MUST_DRAW_OR_REPLACE_WITH_DISCARD;

    // Record the previous card, if set.
    uint8_t player_index = game_player_index(game);
    finger_t finger = game->players[player_index].hand[finger_index];
    if (finger_is_cleared(game->players[player_index].hand[finger_index])) return ERROR_FINGER_CLEARED;

    // Set the selected finger to the drawn card.
    uint8_t discard_card_index = game->discard_card_index;
    game->discard_card_index = -1;
    hand_reveal(game->players[player_index].hand, finger_index, discard_card_index);

    // If the finger was already revealed, put that card on the discard pile.
    // Otherwise, use the random draw passed in as an argument.
    if (finger_is_revealed(finger)) {
        game->discard_card_index = finger.card_index;
    } else {        
        // Draw the card from all available cards.
        if (game->draw_pile[replaced_card_index] == 0) return ERROR_DRAW_EXAUSTED;
        game->draw_pile[replaced_card_index] -= 1;

        // Recycle discards if we've exhausted the draw pile.
        game_restock_draw_pile_if_empty(game);

        // Set it to the discard.
        game->discard_card_index = replaced_card_index;
    }

    // If the reveal cleared a column, put the current top discard in the
    // discard pile along with two of the cleared column cards. The last card
    // in the cleared column becomes the new discard.
    if (finger_is_cleared(game->players[player_index].hand[finger_index])) {
        game->discard_pile[game->discard_card_index] += 1;
        game->discard_pile[discard_card_index] += 2;
        game->discard_card_index = discard_card_index;
    }

    // Check if we need to end the game.
    if (!game_is_ending(game) && hand_is_revealed(game->players[player_index].hand)) {
        game->player_end_index = player_index;
    }

    // Transition. If we're finishing the endgame, go to reveal everything.
    game->turn_index += 1;
    if ((player_index + 1) % game->player_count == game->player_end_index) {
        game->state = GAME_REVEAL_HIDDEN_CARDS;
    } else {
        game->state = GAME_DRAW_OR_REPLACE_WITH_DISCARD;
    }

    return OK;
}
