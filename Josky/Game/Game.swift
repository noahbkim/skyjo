import SwiftUI
import SpriteKit

let CARDS: [Int: Int] = [
    -2: 5,
    -1: 10,
    0: 15,
    1: 10,
    2: 10,
    3: 10,
    4: 10,
    5: 10,
    6: 10,
    7: 10,
    8: 10,
    9: 10,
    10: 10,
    11: 10,
    12: 10
]

let CARD_VALUES: [Int] = Array(CARDS.keys)
let CARD_COUNTS: [Int] = Array(CARDS.values)

let HAND_ROWS = 3
let HAND_COLUMNS = 4
let HAND_COUNT = HAND_ROWS * HAND_COLUMNS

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

struct Player {
    let score: Int
    let hand: [Finger]
    
    var is_hand_revealed: Bool {
        return self.hand.allSatisfy { $0.is_cleared || $0.is_revealed }
    }
    
    var hand_score: Int {
        assert(self.is_hand_revealed)
        return self.hand.map { $0.card_value! }.reduce(0, +)
    }
    
    var hand_score_revealed: Int {
        return self.hand.filter { $0.is_revealed }.map { $0.card_value! }.reduce(0, +)
    }

    var hand_count_hidden: Int { return self.hand.count { $0.is_hidden } }
    var hand_count_revealed: Int { return self.hand.count { $0.is_revealed } }
    var hand_count_cleared: Int { return self.hand.count { $0.is_cleared } }
    
    func with_card(finger_index: Int, card_index: Int) -> Player {
        assert(!self.hand[finger_index].is_cleared)
        
        var hand = self.hand[..<finger_index]
            + [.Revealed(card_index: card_index)]
            + self.hand[finger_index...]
        
        let column_start = finger_index / HAND_ROWS
        let column_end = column_start + HAND_ROWS
        let column = hand[column_start..<column_end]
        if column.allSatisfy({ $0 == .Revealed(card_index: card_index) }) {
            hand = hand[..<column_start]
                + Array(repeating: .Hidden, count: HAND_ROWS)
                + hand[column_end...]
        }
        
        return Player(score: self.score, hand: self.hand)
    }
    
    func with_score(score: Int) -> Player {
        return Player(score: score, hand: self.hand)
    }
}

extension Player {
    init() {
        self.score = 0
        self.hand = Array(repeating: .Hidden, count: HAND_COUNT)
    }
}

enum GameState {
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
    let draw_pile: [Int]
    let draw_card_index: Int?
    let discard_pile: [Int]
    let discard_card_index: Int?
    let players: [Player]
    let player_start_index: Int  /// Started this game
    let player_end_index: Int?  /// Ended last game
    
    var player_index: Int { (self.player_start_index + self.turn_index) % self.players.count }
    var player: Player { self.players[self.player_index] }
}

extension Game {
    init(players: Int) {
        self.state = .DEAL_FIRST_CARDS
        self.game_index = 0
        self.turn_index = 0
        self.draw_pile = CARD_VALUES
        self.draw_card_index = nil
        self.discard_pile = Array(repeating: 0, count: CARD_VALUES.count)
        self.discard_card_index = nil
        self.players = Array(repeating: Player(), count: players)
        self.player_start_index = 0
        self.player_end_index = nil
    }
}
