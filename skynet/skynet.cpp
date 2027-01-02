#include "skynet.hpp"

#include <algorithm>

namespace skynet {

struct Range {
    size_t begin{}; // inclusive
    size_t end{};   // exclusive

    constexpr size_t operator[](size_t index) const noexcept {
        assert(this->begin + index < this->end);
        return this->begin + index;
    }

    constexpr size_t size() const noexcept { return this->end - this->begin; }
    constexpr bool is_empty() const noexcept { return this->end == this->begin; }
};

struct Layout {
    size_t cursor{};

    constexpr size_t take() noexcept {
        size_t index = this->cursor;
        this->cursor += 1;
        return index;
    }

    constexpr Range take(size_t n) noexcept {
        size_t index = this->cursor;
        this->cursor += n;
        return Range{index, index + n};
    }

    constexpr size_t size() const noexcept { return this->cursor; }
    constexpr bool is_empty() const noexcept { return this->cursor == 0; }
};

size_t encode_spatial(const skyjo_game_t& game, float* state) {
    assert(game.player_count == 2);
    assert(game.rules.hand_row_count == 3);
    assert(game.rules.hand_column_count == 4);
    assert(game.rules.card_value_count == 15);

    size_t player_count = game.player_count;
    size_t hand_row_count = game.rules.hand_row_count;
    size_t hand_column_count = game.rules.hand_column_count;
    size_t card_value_count = game.rules.card_value_count;

    // Include the hidden and cleared as discrete finger states.
    size_t hand_finger_count = hand_row_count * hand_column_count;
    size_t hand_finger_size = card_value_count + 2;
    size_t spatial_size = player_count * hand_finger_count * hand_finger_size;

    // Offer the expected length of the buffer if none is provided.
    if (state == nullptr) {
        return spatial_size;
    }

    // Otherwise, zero the buffer.
    for (size_t i = 0; i < spatial_size; ++i) {
        state[i] = 0;
    }

    // Tensor shape is [players, fingers (row-wise), card value indices].
    for (size_t player_index_relative = 0; player_index_relative < player_count; ++player_index_relative) {
        size_t player_index = (skyjo_game_get_player_index(&game) + player_index_relative) % player_count;
        size_t player_offset = player_index_relative * hand_finger_count * hand_finger_size;

        for (size_t finger_index_columnar = 0; finger_index_columnar < hand_finger_count; ++finger_index_columnar) {
            skyjo_finger_t finger = game.players[player_index].hand.fingers[finger_index_columnar];

            // TODO: reorient the finger order and retrain.
            size_t row_index = finger_index_columnar % hand_row_count;
            size_t column_index = finger_index_columnar / hand_row_count;
            size_t finger_index = row_index * game.rules.hand_column_count + column_index;
            size_t finger_offset = finger_index * hand_finger_size;

            size_t finger_state_offset = skyjo_finger_is_cleared(finger)  ? card_value_count + 1
                                         : skyjo_finger_is_hidden(finger) ? card_value_count + 0
                                                                          : finger.card_value_index;

            state[player_offset + finger_offset + finger_state_offset] = 1;
        }
    }

    return spatial_size;
}

size_t encode_nonspatial(const skyjo_game_t& game, float* state) {
    assert(game.player_count == 2);
    assert(game.rules.hand_row_count == 3);
    assert(game.rules.hand_column_count == 4);
    assert(game.rules.card_value_count == 15);

    // TODO: reorder this more seniscally
    Layout layout;
    Range draw_or_discard_range = layout.take(game.rules.card_value_count);       // [0, 15)
    Range discard_pile_range = layout.take(game.rules.card_value_count);          // [15, 30)
    size_t reveal_second_card_offset = layout.take();                             // 30
    size_t draw_or_replace_with_discard_offset = layout.take();                   // 31
    size_t discard_draw_and_reveal_or_replace_with_draw_offset = layout.take();   // 32
    size_t replace_with_discard_offset = layout.take();                           // 33
    Range player_scores_range = layout.take(SKYJO_PLAYER_MAX);                    // [34, 42)
    Range player_turn_index_last_revealed_range = layout.take(SKYJO_PLAYER_MAX);  // [42, 50)
    Range draw_plus_hidden_pile_range = layout.take(game.rules.card_value_count); // [50, 65)
    size_t turn_index_offset = layout.take();                                     // 65
    size_t decisions_remaining_offset = layout.take();                            // 66
    Range player_turn_count_since_last_revealed_range = layout.take(2);           // [67-69)
    size_t nonspatial_size = layout.size();

    // Offer the expected length of the buffer if none is provided.
    if (state == nullptr) {
        return nonspatial_size;
    }

    // Otherwise, zero the buffer.
    for (size_t i = 0; i < nonspatial_size; ++i) {
        state[i] = 0;
    }

    for (size_t card_value_index = 0; card_value_index < game.rules.card_value_count; ++card_value_index) {
        state[discard_pile_range[card_value_index]] = game.discard_pile.card_value_counts[card_value_index];
        state[draw_plus_hidden_pile_range[card_value_index]] =
            game.draw_pile.card_value_counts[card_value_index]
            + (game.hidden_pile_is_set ? game.hidden_pile.card_value_counts[card_value_index] : 0);
    }

    if (game.state == SKYJO_GAME_REVEAL_SECOND_CARD) {
        state[draw_or_discard_range[game.discard_card_value_index]] = 1;
        state[reveal_second_card_offset] = 1;
    } else if (game.state == SKYJO_GAME_DRAW_OR_TAKE_DISCARD) {
        state[draw_or_discard_range[game.discard_card_value_index]] = 1;
        state[draw_or_replace_with_discard_offset] = 1;
    } else if (game.state == SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW) {
        state[draw_or_discard_range[game.draw_card_value_index]] = 1;
        // TODO: retrain with separate draw and discards in nonspatial.
        state[discard_pile_range[game.discard_card_value_index]] += 1;
        state[discard_draw_and_reveal_or_replace_with_draw_offset] = 1;
    } else if (game.state == SKYJO_GAME_REPLACE_WITH_DISCARD) {
        state[draw_or_discard_range[game.discard_card_value_index]] = 1;
        state[replace_with_discard_offset] = 1;
    } else {
        assert(false);
    }

    // TODO: maybe retrain with this simplified?
    bool is_revealing_second_card = game.state == SKYJO_GAME_REVEAL_SECOND_CARD;

    // The model counts revealing the second card as the first turn indices.
    size_t player_start_index = game.player_start_index;
    size_t turn_index = player_start_index + game.turn_index;
    if (!is_revealing_second_card) {
        turn_index += game.player_count;
    }

    state[turn_index_offset] = turn_index;

    for (size_t relative_player_index = 0; relative_player_index < game.player_count; ++relative_player_index) {
        size_t player_index = (player_start_index + game.turn_index + relative_player_index) % game.player_count;
        const skyjo_player_t& player = game.players[player_index];

        // Convert turn count into a turn index.
        size_t turn_index_last_revealed = player_start_index;
        if (!is_revealing_second_card) {
            turn_index_last_revealed += player.turn_count_last_revealed * game.player_count
                                        + (player_index - player_start_index + game.player_count) % game.player_count;
        }

        state[player_scores_range[relative_player_index]] = player.score;
        state[player_turn_index_last_revealed_range[relative_player_index]] = turn_index_last_revealed;
        state[player_turn_count_since_last_revealed_range[relative_player_index]] =
            turn_index - turn_index_last_revealed;
    }

    if (!skyjo_game_is_round_ending(&game)) {
        state[decisions_remaining_offset] = -1;
    } else if (game.state == SKYJO_GAME_DRAW_OR_TAKE_DISCARD) {
        state[decisions_remaining_offset] = 2;
    } else {
        state[decisions_remaining_offset] = 1;
    }

    return nonspatial_size;
}

/// Average the logits of every finger that's equivalent to this one, i.e. has the
/// same contents and is in a column with the same contents (in any order).
/// SLOP SLOP SLOP SLOP
float decode_move_finger(const skyjo_game_t& game, const float* policy_finger_logits, size_t finger_index_columnar) {
    size_t hand_row_count = game.rules.hand_row_count;
    size_t hand_column_count = game.rules.hand_column_count;
    const skyjo_finger_t* fingers = game.players[skyjo_game_get_player_index(&game)].hand.fingers;

    auto is_same = [](skyjo_finger_t a, skyjo_finger_t b) {
        return a.state == b.state && a.card_value_index == b.card_value_index;
    };

    const skyjo_finger_t* column = fingers + finger_index_columnar / hand_row_count * hand_row_count;
    float total = 0;
    size_t count = 0;
    for (size_t column_index = 0; column_index < hand_column_count; ++column_index) {
        const skyjo_finger_t* other_column = fingers + column_index * hand_row_count;
        if (!std::is_permutation(column, column + hand_row_count, other_column, is_same)) {
            continue;
        }
        for (size_t row_index = 0; row_index < hand_row_count; ++row_index) {
            if (is_same(fingers[finger_index_columnar], other_column[row_index])) {
                total += policy_finger_logits[row_index * hand_column_count + column_index];
                count += 1;
            }
        }
    }
    return total / count;
}

/// SLOP SLOP SLOP SLOP
Move decode_move(const skyjo_game_t& game, const float* policy_logits) {
    assert(game.player_count == 2);
    assert(game.rules.hand_row_count == 3);
    assert(game.rules.hand_column_count == 4);

    size_t hand_row_count = game.rules.hand_row_count;
    size_t hand_column_count = game.rules.hand_column_count;
    size_t hand_finger_count = hand_row_count * hand_column_count;
    const skyjo_finger_t* fingers = game.players[skyjo_game_get_player_index(&game)].hand.fingers;

    Layout layout;
    size_t reveal_same_column_offset = layout.take();                     // 0
    size_t reveal_same_row_offset = layout.take();                        // 1
    size_t draw_card_offset = layout.take();                              // 2
    size_t take_discard_offset = layout.take();                           // 3
    Range discard_draw_and_reveal_range = layout.take(hand_finger_count); // [4, 16)
    Range replace_range = layout.take(hand_finger_count);                 // [16, 28)

    // Offer the expected length of the policy if none is provided.
    if (game.state == SKYJO_GAME_REVEAL_SECOND_CARD) {
        size_t finger_index = 0;
        while (!skyjo_finger_is_revealed(fingers[finger_index])) {
            finger_index += 1;
        }

        size_t row_index = finger_index % hand_row_count;
        size_t column_index = finger_index / hand_row_count;
        if (policy_logits[reveal_same_column_offset] >= policy_logits[reveal_same_row_offset]) {
            row_index = (row_index + 1) % hand_row_count;
        } else {
            column_index = (column_index + 1) % hand_column_count;
        }
        return Move{MoveKind::REVEAL_SECOND_CARD, (uint8_t)(column_index * hand_row_count + row_index)};
    }

    else if (game.state == SKYJO_GAME_DRAW_OR_TAKE_DISCARD) {
        bool is_drawing = policy_logits[draw_card_offset] >= policy_logits[take_discard_offset];
        return Move{is_drawing ? MoveKind::DRAW_CARD : MoveKind::TAKE_DISCARD, 0};
    }

    bool is_drawn = game.state == SKYJO_GAME_DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW;
    assert(is_drawn || game.state == SKYJO_GAME_REPLACE_WITH_DISCARD);
    MoveKind replace_kind = is_drawn ? MoveKind::REPLACE_WITH_DRAW : MoveKind::REPLACE_WITH_DISCARD;

    Move best_move{};
    float best_logit = -std::numeric_limits<float>::infinity();
    auto consider = [&](MoveKind kind, Range range, size_t finger_index) {
        float logit = decode_move_finger(game, policy_logits + range.begin, finger_index);
        if (logit > best_logit) {
            best_move = Move{kind, static_cast<uint8_t>(finger_index)};
            best_logit = logit;
        }
    };

    for (size_t finger_index = 0; finger_index < hand_finger_count; ++finger_index) {
        if (is_drawn && skyjo_finger_is_hidden(fingers[finger_index])) {
            consider(MoveKind::DISCARD_DRAW_AND_REVEAL, discard_draw_and_reveal_range, finger_index);
        }
        if (!skyjo_finger_is_cleared(fingers[finger_index])) {
            consider(replace_kind, replace_range, finger_index);
        }
    }

    assert(best_logit > -std::numeric_limits<float>::infinity()); // Otherwise, the logits are invalid
    return best_move;
}

} // namespace skynet
