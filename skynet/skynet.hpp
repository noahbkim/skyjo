#pragma once

#include "skyjo.h"

#include <cstddef>

#define SKYNET_SPATIAL_SIZE 408   // 1 x 2 x 3 x 4 x 17
#define SKYNET_NONSPATIAL_SIZE 69 // 1 x 69
#define SKYNET_POLICY_SIZE 28     // 1 x 28

namespace skynet {

size_t encode_spatial(const skyjo_game_t& game, float* state = nullptr);
size_t encode_nonspatial(const skyjo_game_t& game, float* state = nullptr);

enum class MoveKind : uint8_t {
    REVEAL_SECOND_CARD = 0,
    DRAW_CARD,    // Ignores the finger
    TAKE_DISCARD, // Ignores the finger
    REPLACE_WITH_DRAW,
    DISCARD_DRAW_AND_REVEAL,
    REPLACE_WITH_DISCARD,
};

struct Move {
    using Kind = MoveKind;

    Kind kind;
    uint8_t finger_index;
};

/// SLOP SLOP SLOP SLOP
float decode_move_finger(const skyjo_game_t& game, const float* policy_finger_logits, size_t finger_index_columnar);
Move decode_move(const skyjo_game_t& game, const float* policy_logits);

} // namespace skynet
