import SwiftUI
import SpriteKit

struct Pile {
    let value: Int
    let count: Int
    
    func with_card_added() -> Self {
        return Self(value: self.value, count: self.count + 1)
    }
    
    func with_card_removed() -> Self {
        assert(self.count > 0)
        return Self(value: self.value, count: self.count - 1)
    }
}

struct Deck {
    let piles: [Pile]
    
    func with_card_added(card_index: Int) -> Self {
        let piles = self.piles[..<card_index]
            + [self.piles[card_index].with_card_added()]
            + self.piles[card_index...]
        return Self(piles: Array(piles))
    }
    
    func with_card_removed(card_index: Int) -> Self {
        let piles = self.piles[..<card_index]
            + [self.piles[card_index].with_card_removed()]
            + self.piles[card_index...]
        return Self(piles: Array(piles))
    }
}

extension Deck {
    init() {
        self.piles = [
            Pile(value: -2, count: 5),
            Pile(value: -1, count: 10),
            Pile(value: 0, count: 15),
            Pile(value: 1, count: 10),
            Pile(value: 2, count: 10),
            Pile(value: 3, count: 10),
            Pile(value: 4, count: 10),
            Pile(value: 5, count: 10),
            Pile(value: 6, count: 10),
            Pile(value: 7, count: 10),
            Pile(value: 8, count: 10),
            Pile(value: 9, count: 10),
            Pile(value: 10, count: 10),
            Pile(value: 11, count: 10),
            Pile(value: 12, count: 10)
        ]
    }
    
    func empty() -> Self {
        return Self(piles: self.piles.map { Pile(value: $0.value, count: 0) })
    }
}

enum Finger: Equatable {
    case Hidden
    case Revealed(card_index: Int)
    case Cleared
    
    var card_index: Int? {
        switch self {
        case .Hidden: return nil
        case .Revealed(let card_index): return card_index
        case .Cleared: return nil
        }
    }
    
    var card_value: Int? {
        self.card_index.map { CARD_VALUES[$0] }
    }
    
    var is_hidden: Bool { self == .Hidden }
    var is_revealed: Bool { if case .Revealed = self { return true } else { return false }}
    var is_cleared: Bool { self == .Cleared }
}

struct Hand {
    let fingers: [Finger]
    let row_count: Int
    let column_count: Int
    
    var is_hand_revealed: Bool {
        return self.fingers.allSatisfy { $0.is_cleared || $0.is_revealed }
    }
    
    var hand_score: Int {
        assert(self.is_hand_revealed)
        return self.fingers.map { $0.card_value! }.reduce(0, +)
    }
    
    var hand_score_revealed: Int {
        return self.fingers.filter { $0.is_revealed }.map { $0.card_value! }.reduce(0, +)
    }

    var hand_count_hidden: Int { return self.fingers.count { $0.is_hidden } }
    var hand_count_revealed: Int { return self.fingers.count { $0.is_revealed } }
    var hand_count_cleared: Int { return self.fingers.count { $0.is_cleared } }
    
    func with_card(finger_index: Int, card_index: Int) -> Self {
        assert(!self.fingers[finger_index].is_cleared)
        
        var fingers = self.fingers[..<finger_index]
            + [.Revealed(card_index: card_index)]
            + self.fingers[finger_index...]
        
        let column_start = finger_index / self.row_count
        let column_end = column_start + self.row_count
        let column = fingers[column_start..<column_end]
        if column.allSatisfy({ $0 == .Revealed(card_index: card_index) }) {
            fingers = fingers[..<column_start]
                + Array(repeating: .Hidden, count: self.row_count)
                + fingers[column_end...]
        }
        
        return Hand(fingers: Array(fingers), row_count: self.row_count, column_count: self.column_count)
    }
}

extension Hand {
    init() {
        self.row_count = 3
        self.column_count = 4
        self.fingers = Array(repeating: .Hidden, count: self.row_count * self.column_count)
    }
}

struct Player {
    let score: Int
    let hand: Hand
    
    func with_hand(hand: Hand) -> Self {
        return Self(score: self.score, hand: hand)
    }
    
    func with_card(finger_index: Int, card_index: Int) -> Self {
        return self.with_hand(self.hand.with_card(finger_index, card_index))
    }

    func with_score(score: Int) -> Self {
        return Self(score: score, hand: self.hand)
    }
}

extension Player {
    init() {
        self.score = 0
        self.hand = Hand()
    }
}

enum GameState {
    case FLIP_DISCARD
    case DEAL_FIRST_CARDS
    case REVEAL_SECOND_CARD
    case DRAW_OR_REPLACE_WITH_DISCARD
    case DISCARD_DRAW_AND_REVEAL_OR_REPLACE_WITH_DRAW
    case REVEAL_HIDDEN_CARDS
}

struct Game {
    let state: GameState
    let game_index: Int
    let turn_index: Int
    let draw_pile: Deck
    let draw_card_index: Int?
    let discard_pile: Deck
    let discard_card_index: Int?
    let players: [Player]
    let player_start_index: Int  /// Started this game
    let player_end_index: Int?  /// Ended last game
    
    var player_index: Int { (self.player_start_index + self.turn_index) % self.players.count }
    var player: Player { self.players[self.player_index] }
    
    func with_first_card_revealed(finger_index: Int, card_index: Int) -> Self {
        assert(self.state == .FLIP_DISCARD)
        
        let players = self.players[..<player_index]
            + [self.players[player_index].with_card(finger_index: finger_index, card_index: card_index)]
            + self.players[player_index...]
        
        return Self(
            state: self.state,
            game_index: self.game_index,
            turn_index: self.turn_index,
            draw_pile: self.draw_pile.with_card_removed(card_index: card_index),
            draw_card_index: self.draw_card_index,
            discard_pile: self.discard_pile,
            discard_card_index: self.discard_card_index,
            players: self.players,
            player_start_index: self.player_start_index,
            player_end_index: self.player_end_index,
        )
    }
}

extension Game {
    init(deck: Deck, players: [Player]) {
        self.state = .DEAL_FIRST_CARDS
        self.game_index = 0
        self.turn_index = 0
        self.draw_pile = deck
        self.draw_card_index = nil
        self.discard_pile = deck.empty()
        self.discard_card_index = nil
        self.players = players
        self.player_start_index = 0
        self.player_end_index = nil
    }
    
    init(players: Int) {
        self.init(deck: Deck(), players: Array(repeating: Player(), count: players))
    }
}
