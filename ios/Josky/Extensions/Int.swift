extension Int {
    static func randomIndex<R: RandomNumberGenerator>(weights: [Int], using rng: inout R) -> Int {
        precondition(!weights.isEmpty, "weights must not be empty")
        precondition(weights.allSatisfy({ $0 >= 0 }), "weights must not be negative")
        let total = weights.reduce(0, +)
        precondition(total > 0, "total weight must be positive")
        
        let needle = Int.random(in: 0..<total, using: &rng)
        var haystack = 0
        for (i, weight) in weights.enumerated() {
            haystack += weight
            if needle < haystack {
                return i
            }
        }
        
        preconditionFailure("unreachable")
    }
    
    static func randomIndex(weights: [Int]) -> Int {
        var rng = SystemRandomNumberGenerator()
        return Self.randomIndex(weights: weights, using: &rng)
    }
}

