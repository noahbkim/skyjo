#include "skyjo.h"

skyjo_result_t new_game_elsewhere(skyjo_game_t *game);

int
main(void)
{
    skyjo_game_t game;
    return new_game_elsewhere(&game) == SKYJO_OK && game.player_count == 2 ? 0 : 1;
}
