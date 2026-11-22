#pragma once

#include "random.hpp"
#include <algorithm>
#include <array>
#include <numeric>

namespace skyjo_native {
namespace py = pybind11;

constexpr int kActions = 28, kPackedStateSize = 92, kSpatialSize = 408,
              kNonspatialSize = 69;
constexpr int kDeckCounts[15] = {5, 10, 15, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10};

struct State {
    std::array<int16_t, 50> game{};
    std::array<int16_t, 24> board{};
    std::array<int16_t, 15> deck{};
    int turn = 0, countdown = -1, pending = -1;

    // Validate external states once on entry, never on every simulated transition.
    // Conservation tests live against the reference engine; these bounds protect
    // indexed storage and rule dispatch even when an adapter supplies bad data.
    void validate() const {
        auto binary = [](int v) { return v == 0 || v == 1; };
        if (!std::all_of(game.begin(), game.begin() + 15, binary) ||
            std::accumulate(game.begin(), game.begin() + 15, 0) != 1 ||
            !std::all_of(game.begin() + 30, game.begin() + 34, binary) ||
            std::accumulate(game.begin() + 30, game.begin() + 34, 0) != 1) {
            throw std::invalid_argument("state needs one top card and one phase");
        }
        if (!std::all_of(board.begin(), board.end(),
                         [](int v) { return v >= 0 && v <= 16; }) ||
            !std::all_of(deck.begin(), deck.end(), [](int v) { return v >= 0; }) ||
            !std::all_of(game.begin() + 15, game.begin() + 30,
                         [](int v) { return v >= 0; }) ||
            turn < 0 || countdown < -1 || countdown > 2 || pending < -1 || pending >= 15) {
            throw std::invalid_argument("state has out-of-range fields");
        }
    }
    int player() const { return turn % 2; }
    int top() const {
        for (int c = 0; c < 15; ++c) {
            if (game[c]) {
                return c;
            }
        }
        throw std::runtime_error("missing top card");
    }
    int phase() const {
        for (int i = 0; i < 4; ++i) {
            if (game[30 + i]) {
                return i;
            }
        }
        throw std::runtime_error("missing phase");
    }
    void phase(int p) {
        for (int i = 0; i < 4; ++i) {
            game[30 + i] = (i == p);
        }
    }
    int hidden(int p = -1) const {
        return int(std::count(board.begin() + (p < 0 ? 0 : 12 * p),
                              board.begin() + (p < 0 ? 24 : 12 * (p + 1)), 15));
    }
    int slack() const { return std::accumulate(deck.begin(), deck.end(), 0) - hidden(); }
    int swap_top(int card) {
        int old = top();
        game[old] = 0;
        game[card] = 1;
        return old;
    }
    void push_top(int card) { ++game[15 + swap_top(card)]; }
    void rotate() {
        std::swap(game[34], game[35]);
        std::swap(game[42], game[43]);
        for (int i = 0; i < 12; ++i) {
            std::swap(board[i], board[i + 12]);
        }
    }
    void clear(int col) {
        int card = board[col];
        if (card < 15 && board[col + 4] == card && board[col + 8] == card) {
            board[col] = board[col + 4] = board[col + 8] = 16;
            for (int j = 0; j < 3; ++j) {
                push_top(card);
            }
        }
    }
    int sample(Random &rng) {
        int total = std::accumulate(deck.begin(), deck.end(), 0);
        if (!total) {
            for (int c = 0; c < 15; ++c) {
                deck[c] = game[15 + c];
                game[15 + c] = 0;
                total += deck[c];
            }
            if (!total) {
                throw std::runtime_error("empty deck and discards");
            }
        }
        if (pending >= 0) {
            int c = pending;
            pending = -1;
            return c;
        }
        int pick = int(rng.uniform() * total);
        for (int c = 0; c < 15; ++c) {
            if (pick < deck[c]) {
                return c;
            }
            pick -= deck[c];
        }
        throw std::runtime_error("invalid card sample");
    }
    void reveal(int slot, Random &rng) {
        if (board[slot] != 15) {
            throw std::runtime_error("reveal visible slot");
        }
        int c = sample(rng);
        board[slot] = c;
        --deck[c];
        clear(slot % 4);
    }
    void finish_turn(int last) {
        rotate();
        if (countdown < 0 && (hidden(1) == 0 || (turn - last) / 2 > 20)) {
            countdown = 2;
        } else if (countdown >= 0) {
            --countdown;
        }
        ++turn;
    }
    std::array<int, 2> raw_scores() const {
        std::array<int, 2> result{};
        for (int i = 0; i < 24; ++i) {
            if (board[i] < 15) {
                result[i / 12] += board[i] - 2;
            }
        }
        return result;
    }
    std::array<int, 2> round_scores() const {
        auto r = raw_scores();
        // Ending player (current seat zero) is charged first, exactly as reference.
        if (r[0] >= r[1] || (turn - game[42]) / 2 > 20) {
            r[0] *= 2;
        }
        if ((turn - game[43]) / 2 > 20) {
            r[1] *= 2;
        }
        return r;
    }
    std::array<int, 2> totals() const {
        auto r = countdown == 0 ? round_scores() : std::array<int, 2>{};
        r[0] += game[34];
        r[1] += game[35];
        return r;
    }
    bool game_over() const {
        auto r = totals();
        return countdown == 0 && (r[0] >= 100 || r[1] >= 100);
    }
    std::array<float, 2> terminal_value() const {
        auto t = totals();
        float v = t[0] == t[1] ? .5f : float(t[0] < t[1]);
        return player() == 0 ? std::array<float, 2>{v, 1 - v}
                             : std::array<float, 2>{1 - v, v};
    }
    std::array<int, 28> legal() const {
        std::array<int, 28> out{};
        if (countdown == 0) {
            return out;
        }
        int p = phase();
        if (p == 0) {
            out[0] = out[1] = 1;
        } else if (p == 1) {
            out[2] = out[3] = 1;
        } else {
            for (int i = 0; i < 12; ++i) {
                if (p == 2 && board[i] == 15) {
                    out[4 + i] = 1;
                }
                if (board[i] != 16) {
                    out[16 + i] = 1;
                }
            }
        }
        return out;
    }
    bool random_action(int a) const {
        return a < 3 || (a >= 4 && a < 16) || (a >= 16 && board[a - 16] == 15);
    }
    State apply(int a, Random &rng) const {
        State s = *this;
        if (countdown == 0 || a < 0 || a >= 28 || !legal()[a]) {
            throw std::runtime_error("illegal action");
        }
        if (a < 2) {
            s.reveal(a == 0 ? 4 : 1, rng);
            s.game[42] = s.turn;
            s.finish_turn(s.turn);
            if (std::count_if(s.board.begin(), s.board.end(),
                              [](int c) { return c < 15; }) == 4) {
                s.phase(1);
                s.pending = -1;
                s.countdown = -1;
            }
        } else if (a == 2) {
            int c = s.sample(rng);
            s.push_top(c);
            --s.deck[c];
            s.phase(2);
            if (s.countdown >= 0) {
                --s.countdown;
            }
        } else if (a == 3) {
            s.phase(3);
            if (s.countdown >= 0) {
                --s.countdown;
            }
        } else if (a < 16) {
            s.reveal(a - 4, rng);
            s.game[42] = s.turn;
            s.phase(1);
            s.finish_turn(s.turn);
        } else {
            int slot = a - 16, old = s.board[slot], last = s.game[42];
            if (old == 15) {
                old = s.sample(rng);
                --s.deck[old];
                last = s.turn;
                s.game[42] = s.turn;
            }
            s.board[slot] = s.swap_top(old);
            s.clear(slot % 4);
            s.phase(1);
            s.finish_turn(last);
        }
        if (s.countdown == 0) {
            for (int p = 0; p < 2; ++p) {
                for (int slot = 0; slot < 12; ++slot) {
                    if (s.board[slot] == 15) {
                        s.reveal(slot, rng);
                    }
                }
                s.rotate();
            }
        }
        return s;
    }
    static State fresh(Random &rng, int starting = 0, std::array<int, 2> scores = {0, 0}) {
        State s;
        s.board.fill(15);
        std::copy(kDeckCounts, kDeckCounts + 15, s.deck.begin());
        s.phase(0);
        int card = s.sample(rng);
        s.game[card] = 1;
        --s.deck[card];
        s.turn = starting;
        s.game[34] = scores[0];
        s.game[35] = scores[1];
        s.game[42] = s.game[43] = starting;
        for (int p = 0; p < 2; ++p) {
            s.reveal(0, rng);
            s.rotate();
        }
        return s;
    }
    State next_round(Random &rng) const {
        if (countdown != 0 || game_over()) {
            throw std::runtime_error("invalid next round");
        }
        return fresh(rng, player(), totals());
    }
    static State unpack(const int16_t *p) {
        State s;
        std::copy(p, p + 50, s.game.begin());
        std::copy(p + 50, p + 74, s.board.begin());
        std::copy(p + 74, p + 89, s.deck.begin());
        s.turn = p[89];
        s.countdown = p[90];
        s.pending = p[91];
        return s;
    }
    void pack(int16_t *p) const {
        std::copy(game.begin(), game.end(), p);
        std::copy(board.begin(), board.end(), p + 50);
        std::copy(deck.begin(), deck.end(), p + 74);
        p[89] = turn;
        p[90] = countdown;
        p[91] = pending;
    }
    void encode(float *spatial, float *nonspatial, float *mask) const {
        std::fill(spatial, spatial + kSpatialSize, 0.f);
        for (int i = 0; i < 24; ++i) {
            spatial[i * 17 + board[i]] = 1;
        }
        for (int i = 0; i < 50; ++i) {
            nonspatial[i] = game[i];
        }
        for (int i = 0; i < 15; ++i) {
            nonspatial[50 + i] = deck[i];
        }
        nonspatial[65] = turn;
        nonspatial[66] = countdown;
        nonspatial[67] = turn - game[42];
        nonspatial[68] = turn - game[43];
        auto actions = legal();
        for (int i = 0; i < kActions; ++i) {
            mask[i] = actions[i];
        }
    }
};

struct Groups {
    int count = 0;
    std::array<int, kActions> rep{}, group{}, size{};
    explicit Groups(const State &s, bool merge) : Groups(s, merge, s.legal()) {}
    Groups(const State &s, bool merge, const std::array<int, kActions> &mask) {
        group.fill(-1);
        std::array<std::array<int, 3>, 4> columns;
        for (int c = 0; c < 4; ++c) {
            columns[c] = {s.board[c], s.board[c + 4], s.board[c + 8]};
            std::sort(columns[c].begin(), columns[c].end());
        }
        for (int a = 0; a < kActions; ++a) {
            if (mask[a]) {
                int found = -1;
                if (merge && a >= 4) {
                    for (int g = 0; g < count; ++g) {
                        int b = rep[g];
                        if (b < 4 || (a < 16) != (b < 16)) {
                            continue;
                        }
                        int i = a - (a < 16 ? 4 : 16), j = b - (b < 16 ? 4 : 16);
                        if (s.board[i] == s.board[j] && columns[i % 4] == columns[j % 4]) {
                            found = g;
                            break;
                        }
                    }
                }
                if (found < 0) {
                    found = count;
                    rep[count++] = a;
                }
                group[a] = found;
                ++size[found];
            }
        }
    }
};

} // namespace skyjo_native
