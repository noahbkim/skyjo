#include "skyjo.h"

skyjo_result_t new_game_elsewhere(skyjo_game_t *game);

skyjo_result_t
new_game_elsewhere(skyjo_game_t *game)
{
    return skyjo_game_new(game, 2);
}
