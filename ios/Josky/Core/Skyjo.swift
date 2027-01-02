import Skyjo

/// Cases must stay in the same order as `skyjo_result_t`.
enum SkyjoError: UInt8, Equatable, Error {
    case mustRevealDiscard = 1  // 0 is SKYJO_OK
    case mustRevealFirstCard
    case mustRevealSecondCard
    case mustDrawOrTakeDiscard
    case mustDiscardDrawAndRevealOrReplaceWithDraw
    case mustReplaceWithDiscard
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

func check(_ result: skyjo_result_t) throws {
    if let error = SkyjoError(result) {
        throw error
    }
}

struct Rules {
    let inner: skyjo_rules_t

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
    var inner: skyjo_game_t

    init(_ inner: skyjo_game_t) {
        self.inner = inner
    }

    init(playerCount: Int) {
        self.inner = skyjo_game_t()
        skyjo_game_new(&self.inner, UInt8(playerCount))
    }
    
    enum State: UInt8, Equatable {
        case revealDiscard = 0
        case revealFirstCard
        case revealSecondCard
        case drawOrTakeDiscard
        case discardDrawAndRevealOrReplaceWithDraw
        case replaceWithDiscard
        case revealHiddenCards
        case scoreAndDealNextRound
        
        init?(_ state: skyjo_game_state_t) {
            guard let state = State(rawValue: state.rawValue) else {
                preconditionFailure("unknown state \(state.rawValue)")
            }
            self = state
        }
    }

    var rules: Rules { Rules(inner: self.inner.rules) }
    
    var roundIndex: Int { Int(self.inner.round_index) }
    var turnIndex: Int { Int(self.inner.turn_index) }
    var state: State { State(self.inner.state)! }
    
    var drawPile: [Int] {
        withUnsafeBytes(of: self.inner.draw_pile) {
            $0.bindMemory(to: UInt8.self)
                .prefix(self.rules.cardValueCount)
                .map(Int.init)
        }
    }
    
    
    var hiddenPile: [Int] {
        if self.inner.hidden_pile_is_set {
            withUnsafeBytes(of: self.inner.hidden_pile) {
                $0.bindMemory(to: UInt8.self)
                    .prefix(self.rules.cardValueCount)
                    .map(Int.init)
            }
        } else {
            self.drawPile
        }
    }
    
    var discardPile: [Int] {
        withUnsafeBytes(of: self.inner.discard_pile) {
            $0.bindMemory(to: UInt8.self)
                .prefix(self.rules.cardValueCount)
                .map(Int.init)
        }
    }

    var playerCount: Int { Int(self.inner.player_count) }
    var players: [Player] {
        withUnsafeBytes(of: self.inner.players) {
            $0.bindMemory(to: skyjo_player_t.self)
                .prefix(Int(self.inner.player_count))
                .map({ Player(inner: $0, rules: self.rules) })
        }
    }
    
    var playerIndex: Int { withUnsafePointer(to: self.inner) { Int(skyjo_game_get_player_index($0)) } }
    var player: Player {
        withUnsafeBytes(of: self.inner.players) {
            Player(inner: $0.bindMemory(to: skyjo_player_t.self)[self.playerIndex], rules: self.rules)
        }
    }
    
    var lastPlayerIndex: Int { (self.playerIndex + self.playerCount - 1) % self.playerCount }
    var lastPlayer: Player {
        withUnsafeBytes(of: self.inner.players) {
            Player(inner: $0.bindMemory(to: skyjo_player_t.self)[self.lastPlayerIndex], rules: self.rules)
        }
    }

    subscript(index: Int) -> Player {
        precondition(
            (0..<self.playerCount).contains(index),
            "finger index out of bounds"
        )
        return withUnsafeBytes(of: self.inner.players) {
            Player(
                inner: $0.bindMemory(to: skyjo_player_t.self)[index],
                rules: self.rules
            )
        }
    }
    
    func pickRandomDraw() -> Int {
        Int.randomIndex(weights: self.drawPile)
    }
    
    func pickRandomDraw<R: RandomNumberGenerator>(using rng: inout R) -> Int {
        Int.randomIndex(weights: self.drawPile, using: &rng)
    }
    
    func pickRandomHidden() -> Int {
        Int.randomIndex(weights: self.hiddenPile)
    }
    
    func pickRandomHidden<R: RandomNumberGenerator>(using rng: inout R) -> Int {
        Int.randomIndex(weights: self.hiddenPile, using: &rng)
    }

    mutating func revealDiscard(cardValueIndex: Int) throws {
        try check(skyjo_game_reveal_discard(&self.inner, UInt8(cardValueIndex)))
    }
    
    mutating func revealFirstCard(fingerIndex: Int, cardValueIndex: Int) throws {
        try check(skyjo_game_reveal_first_card(&self.inner, UInt8(fingerIndex), UInt8(cardValueIndex)))
    }
    
    mutating func revealSecondCard(fingerIndex: Int, cardValueIndex: Int) throws {
        try check(skyjo_game_reveal_second_card(&self.inner, UInt8(fingerIndex), UInt8(cardValueIndex)))
    }
    
    mutating func drawCard(cardValueIndex: Int) throws {
        try check(skyjo_game_draw_card(&self.inner, UInt8(cardValueIndex)))
    }
    
    mutating func replaceWithDraw(fingerIndex: Int, replacedCardValueIndex: Int) throws {
        try check(skyjo_game_replace_with_draw(&self.inner, UInt8(fingerIndex), UInt8(replacedCardValueIndex)))
    }
    
    mutating func discardDrawAndReveal(fingerIndex: Int, replacedCardValueIndex: Int) throws {
        try check(skyjo_game_discard_draw_and_reveal(&self.inner, UInt8(fingerIndex), UInt8(replacedCardValueIndex)))
    }
    
    mutating func takeDiscard() throws {
        try check(skyjo_game_take_discard(&self.inner))
    }
    
    mutating func replaceWithDiscard(fingerIndex: Int, replacedCardValueIndex: Int) throws {
        try check(skyjo_game_replace_with_discard(&self.inner, UInt8(fingerIndex), UInt8(replacedCardValueIndex)))
    }
    
    mutating func revealHiddenCard(fingerIndex: Int, revealedCardValueIndex: Int) throws {
        try check(skyjo_game_reveal_hidden_card(&self.inner, UInt8(fingerIndex), UInt8(revealedCardValueIndex)))
    }
    
    mutating func scoreAndDealNextRound() throws {
        try check(skyjo_game_score_and_deal_next_round(&self.inner))
    }
}

struct Player {
    let inner: skyjo_player_t
    let rules: Rules

    var score: Int { Int(self.inner.score) }
    var hand: Hand { Hand(inner: self.inner.hand, rules: self.rules) }
}

struct Card {
    let valueIndex: Int
    let rules: Rules

    var value: Int { Int(self.rules.cardValues[self.valueIndex]) }
}

enum Finger {
    case hidden
    case revealed(Card)
    case cleared

    init(inner: skyjo_finger_t, rules: Rules) {
        switch inner.state {
        case SKYJO_FINGER_HIDDEN: self = .hidden
        case SKYJO_FINGER_REVEALED:
            let cardValueIndex = Int(inner.card_value_index)
            let card = Card(valueIndex: cardValueIndex, rules: rules)
            self = .revealed(card)
        case SKYJO_FINGER_CLEARED: self = .cleared
        default: preconditionFailure("unknown finger state \(inner.state)")
        }
    }

    var isHidden: Bool { if case .hidden = self { true } else { false } }
    var isRevealed: Bool { if case .revealed(_) = self { true } else { false } }
    var isCleared: Bool { if case .cleared = self { true } else { false } }
}

struct Hand {
    let inner: skyjo_hand_t
    let rules: Rules

    var fingerCount: Int { self.rules.handFingerCount }
    var fingers: [Finger] {
        withUnsafeBytes(of: self.inner.fingers) {
            $0.bindMemory(to: skyjo_finger_t.self)
                .prefix(self.rules.handFingerCount)
                .map({ Finger(inner: $0, rules: self.rules) })
        }
    }
    
    var score: Int {
        withUnsafePointer(to: self.rules.inner) { rules in
            withUnsafePointer(to: self.inner) { Int(skyjo_hand_get_score(rules, $0)) }
        }
    }

    subscript(index: Int) -> Finger {
        precondition(
            (0..<self.rules.handFingerCount).contains(index),
            "finger index out of bounds"
        )
        return withUnsafeBytes(of: self.inner.fingers) {
            Finger(
                inner: $0.bindMemory(to: skyjo_finger_t.self)[index],
                rules: self.rules
            )
        }
    }
}
