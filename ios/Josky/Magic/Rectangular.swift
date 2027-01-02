import SpriteKit

@MainActor
protocol Rectangular: SKNode {
    var size: CGSize { get set }
}

extension Rectangular {
    var origin: CGPoint {
        get { self.position - CGPoint(reinterpret: self.size / 2) }
        set { self.position = newValue + CGPoint(reinterpret: self.size / 2) }
    }
    
    var rect: CGRect {
        get { CGRect(origin: self.origin, size: self.size) }
        set {
            self.position = CGPoint(x: newValue.midX, y: newValue.midY)
            self.size = newValue.size
        }
    }
}
