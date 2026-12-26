/// Cases must stay in the same order as `skyjo_result_t`.
enum SkyjoError: UInt8, Error {
    case mustRevealDiscard = 1  // 0 is SKYJO_OK
    case mustRevealFirstCard
    case mustRevealSecondCard
    case mustDrawOrReplaceWithDiscard
    case mustDiscardDrawAndRevealOrReplaceWithDraw
    case mustRevealHiddenCards
    case mustScoreAndDealNextRound
    case gameIsIllegal
    case fingerIsRevealed
    case fingerIsCleared
    case drawIsExhausted
    case tooManyPlayers
    case tooFewPlayers
    case tooManyFingers
    case tooFewColumns
    case tooFewRows
    case tooManyCards
    case fingerIndexOutOfBounds
    case cardValueIndexOutOfBounds

    init?(_ result: skyjo_result_t) {
        guard result != SKYJO_OK else { return nil }
        guard let error = SkyjoError(rawValue: result.rawValue) else {
            preconditionFailure("unknown error \(result.rawValue)")
        }
        self = error
    }
}

struct Rules {
    fileprivate var inner: skyjo_rules_t
    
    var handRowCount: Int { Int(self.inner.hand_row_count) }
    var handColumnCount: Int { Int(self.inner.hand_column_count) }
    var handFingerCount: Int { self.handRowCount * self.handColumnCount }
    var cardValueCount: Int { Int(self.inner.card_value_count) }
    
    var cardValueCounts: [Int] {
        withUnsafeBytes(of: self.inner.card_value_counts) {
            $0.bindMemory(to: UInt8.self)
                .prefix(self.cardValueCount)
                .map(Int.init)
        }
    }
    
    var cardValues: [Int] {
        withUnsafeBytes(of: self.inner.card_values) {
            $0.bindMemory(to: Int16.self)
                .prefix(self.cardValueCount)
                .map(Int.init)
        }
    }
}

struct Game {
    fileprivate var inner: skyjo_game_t
    
    var rules: Rules { Rules(inner: self.inner.rules) }
    
    var players: [Player] {
        withUnsafeBytes(of: self.inner.players) {
            $0.bindMemory(to: skyjo_player_t.self)
                .prefix(Int(self.inner.player_count))
                .map({ Player(inner: $0, rules: self.rules) })
        }
    }
}

struct Player {
    fileprivate var inner: skyjo_player_t
    fileprivate var rules: Rules
    
    var score: Int { Int(self.inner.score) }
    var hand: Hand { Hand(inner: self.inner.hand, rules: self.rules) }
}

enum Finger: Equatable {
    case hidden
    case revealed(Int)
    case cleared
    
    init(inner: skyjo_finger_t) {
        switch inner.state {
        case SKYJO_FINGER_HIDDEN: self = .hidden
        case SKYJO_FINGER_REVEALED: self = .revealed(Int(inner.card_value_index))
        case SKYJO_FINGER_CLEARED: self = .cleared
        default: preconditionFailure("unknown finger state \(inner.state)")
        }
    }
}

struct Hand {
    fileprivate var inner: skyjo_hand_t
    fileprivate var rules: Rules
    
    var fingers: [Finger] {
        withUnsafeBytes(of: self.inner.fingers) {
            $0.bindMemory(to: skyjo_finger_t.self)
                .prefix(self.rules.handFingerCount)
                .map({ Finger(inner: $0) })
        }
    }
    
    subscript(index: Int) -> Finger {
        precondition((0..<self.rules.handFingerCount).contains(index), "finger index out of bounds")
        return withUnsafeBytes(of: self.inner.fingers) {
            Finger(inner: $0.bindMemory(to: skyjo_finger_t.self)[index])
        }
    }
}
