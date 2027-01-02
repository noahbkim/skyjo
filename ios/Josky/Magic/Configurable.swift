@MainActor
@dynamicMemberLookup
protocol Configurable: AnyObject {
    associatedtype Options: Equatable
    var options: Options { get set }
}

extension Configurable {
    subscript<Value>(dynamicMember keyPath: WritableKeyPath<Options, Value>) -> Value {
        get { self.options[keyPath: keyPath] }
        set { self.options[keyPath: keyPath] = newValue }
    }
}
