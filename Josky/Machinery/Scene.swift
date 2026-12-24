import SpriteKit

extension SKScene {
    public struct SafeAreaInsets {
        public let top: CGFloat
        public let left: CGFloat
        public let bottom: CGFloat
        public let right: CGFloat

        public static var zero: SafeAreaInsets {
            SafeAreaInsets(top: 0, left: 0, bottom: 0, right: 0)
        }
    }

    public var safeAreaInsets: SafeAreaInsets {
        guard let view = self.view else { return .zero }
        let scaleFactor = self.size.height / view.frame.size.height
        return SafeAreaInsets(
            top: view.safeAreaInsets.top * scaleFactor,
            left: view.safeAreaInsets.left * scaleFactor,
            bottom: view.safeAreaInsets.bottom * scaleFactor,
            right: view.safeAreaInsets.right * scaleFactor
        )
    }
}

extension SKView {
    override open func safeAreaInsetsDidChange() {
        self.scene?.didChangeSize(scene!.size)
    }
}
