// Times random 8-player rounds up to scoring. Only useful for comparing builds of skyjo.h with each other.

#include <time.h>

#include "test.h"

/// Pick an available card, starting from a random one.
static uint8_t
pick(const skyjo_game_t *game, const skyjo_pile_t *pile)
{
    int card = random_below(game->rules.card_value_count);
    for (int i = 0; i < game->rules.card_value_count && pile->card_value_counts[card] == 0; ++i)
    {
        card = (card + 1) % game->rules.card_value_count;
    }
    return (uint8_t)card;
}

int
main(void)
{
    long actions = 0, checksum = 0;
    clock_t start = clock();
    for (int round = 0; round < 200000; ++round)
    {
        skyjo_game_t game;
        CHECK(skyjo_game_new(&game, SKYJO_PLAYER_MAX) == SKYJO_OK, "new");
        skyjo_game_reveal_discard(&game, pick(&game, &game.draw_pile));
        for (int i = 0; game.state != SKYJO_GAME_SCORE_AND_DEAL_NEXT_ROUND; ++i)
        {
            CHECK(i < 100000, "round %d never ended", round);
            uint8_t finger = (uint8_t)random_below(skyjo_rules_get_finger_count(&game.rules));
            uint8_t revealed = pick(&game, skyjo_game_get_reveal_pile(&game));
            bool coin = random_below(2);
            actions += 1;
            switch (game.state)
            {
            case SKYJO_GAME_REVEAL_FIRST_CARD: skyjo_game_reveal_first_card(&game, finger, revealed); break;
            case SKYJO_GAME_REVEAL_SECOND_CARD: skyjo_game_reveal_second_card(&game, finger, revealed); break;
            case SKYJO_GAME_DRAW_OR_TAKE_DISCARD:
                if (coin) skyjo_game_draw_card(&game, pick(&game, &game.draw_pile));
                else skyjo_game_take_discard(&game);
                break;
            case SKYJO_GAME_REPLACE_WITH_DISCARD: skyjo_game_replace_with_discard(&game, finger, revealed); break;
            case SKYJO_GAME_REVEAL_HIDDEN_CARDS:
            {
                const skyjo_hand_t *hand = &game.players[skyjo_game_get_player_index(&game)].hand;
                if (skyjo_finger_is_hidden(hand->fingers[finger]))
                    skyjo_game_reveal_hidden_card_unchecked(&game, finger, revealed);
                break;
            }
            default:
                if (coin) skyjo_game_replace_with_draw(&game, finger, revealed);
                else skyjo_game_discard_draw_and_reveal(&game, finger, revealed);
                break;
            }
        }
        checksum += game.discard_card_value_index;
    }
    double seconds = (double)(clock() - start) / CLOCKS_PER_SEC;
    printf("%.1f ns per action over %ld actions (checksum %ld)\n", seconds * 1e9 / (double)actions, actions, checksum);
    return 0;
}
