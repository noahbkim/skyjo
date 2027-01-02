import SpriteKit

extension SKNode {
    func contains(_ touch: UITouch) -> Bool {
        if let parent = self.parent {
            self.contains(touch.location(in: parent))
        } else {
            false
        }
    }
}
