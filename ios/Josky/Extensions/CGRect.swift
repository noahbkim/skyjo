import CoreGraphics

extension CGRect {
    init(centered size: CGSize) {
        self.init(
            x: -size.width / 2,
            y: -size.height / 2,
            width: size.width,
            height: size.height,
        )
    }
    
    var isZero: Bool { self.origin.isZero && self.size.isZero }
    
    var topLeft: CGPoint { CGPoint(x: self.origin.x, y: self.origin.y + self.height) }
    var topRight: CGPoint { CGPoint(x: self.origin.x + self.width, y: self.origin.y + self.height) }
    var bottomRight: CGPoint { CGPoint(x: self.origin.x + self.width, y: self.origin.y) }
    var bottomLeft: CGPoint { CGPoint(x: self.origin.x, y: self.origin.y) }

    static func + (lhs: CGRect, rhs: CGPoint) -> CGRect {
        return CGRect(origin: lhs.origin + rhs, size: lhs.size)
    }

    static func += (lhs: inout CGRect, rhs: CGPoint) {
        lhs.origin += rhs
    }
    
    static func - (lhs: CGRect, rhs: CGPoint) -> CGRect {
        return CGRect(origin: lhs.origin - rhs, size: lhs.size)
    }

    static func -= (lhs: inout CGRect, rhs: CGPoint) {
        lhs.origin -= rhs
    }
}
