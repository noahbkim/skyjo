import SpriteKit
import GameplayKit

class GameScene: SKScene {
//    var game: Game = Game(players: 2)
//    var player_index = 0
//    
//    var theme: Theme = Theme.DEFAULT
//    var card_size: CGSize = CGSize(width: 50, height: 70)
//
//    override func didMove(to view: SKView) {
//        super.didMove(to: view)
//        self.layout()
//    }
//    
//    override func didChangeSize(_ oldSize: CGSize) {
//        super.didChangeSize(oldSize)
//        self.layout()
//    }
//    
//    func layout() {
//        self.removeAllChildren()
//        
//        let margin = self.card_size.width / 4
//        let xMargin = max(self.safeAreaInsets.left, margin)
//        let yMargin = max(self.safeAreaInsets.bottom, margin)
//        
//        for row_index in 0..<HAND_ROWS {
//            for column_index in 0..<HAND_COLUMNS {
//                let card_index = Int.random(in: 0..<CARDS.count)
//                let finger = Finger.Revealed(card_index: card_index)
//                guard let finger_sprite = spawn(finger, theme: self.theme, size: self.card_size, scale: 1) else { continue }
//                finger_sprite.position = CGPoint(
//                    x: CGFloat(column_index) * (self.card_size.width + margin) + self.card_size.width / 2 + xMargin,
//                    y: CGFloat(row_index) * (self.card_size.height + margin) + self.card_size.height / 2 + yMargin,
//                )
//                self.addChild(finger_sprite)
//            }
//        }
//    }
}
