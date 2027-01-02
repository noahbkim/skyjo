import SpriteKit
import SwiftUI

func tilt(x rx: CGFloat, y ry: CGFloat, size: CGSize, distance: CGFloat = 300) -> SKWarpGeometryGrid {
    let n = 4
    var points: [SIMD2<Float>] = []
    for row in 0...n {
        for column in 0...n {
            let x = (CGFloat(column) / CGFloat(n) - 0.5) * size.width
            let y = (CGFloat(row) / CGFloat(n) - 0.5) * size.height
            let z = -x * sin(ry)
            let scale = distance / (distance - (y * sin(rx) + z * cos(rx)))
            points.append(SIMD2(
                Float(x * cos(ry) * scale / size.width + 0.5),
                Float((y * cos(rx) - z * sin(rx)) * scale / size.height + 0.5)
            ))
        }
    }
    return SKWarpGeometryGrid(columns: n, rows: n, destinationPositions: points)
}

class CardNode: SKSpriteNode, Configurable {
    let highlightNode: SKShapeNode = SKShapeNode()
    let fadeNode: SKShapeNode = SKShapeNode()
    
    enum Effect: Equatable {
        case highlight
        case fade
    }
    
    struct Options: Equatable {
        var cardValue: Int? = nil
        var effect: Effect? = nil
        var theme: Theme = Theme()
    }
    
    var options: Options = Options() {
        didSet {
            guard self.options != oldValue else { return }
            self.update()
        }
    }
    
    override var size: CGSize {
        didSet {
            guard self.size != oldValue else { return }
            self.update()
        }
    }
    
    init() {
        super.init(texture: SKTexture(), color: .clear, size: CGSize())
        self.highlightNode.alpha = 0
        self.fadeNode.alpha = 0
        self.addChild(self.highlightNode)
        self.addChild(self.fadeNode)
        self.update()
    }
    
    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }
    
    func update() {
        guard !self.size.isZero else { return }
        self.texture = self.theme.getCardTexture(
            value: self.cardValue,
            size: self.size,
            scale: self.scene?.view?.traitCollection.displayScale ?? 1,
        )
        
        self.updateHighlightNode()
        self.updateFadeNode()
    }
    
    func updateHighlightNode() {
        self.highlightNode.path = CGPath(roundedRect: CGRect(centered: self.size), cornerWidth: 5, cornerHeight: 5, transform: nil)
        self.highlightNode.strokeColor = UIColor(red: 0.2, green: 0.4, blue: 0.7, alpha: 0.8)
        self.highlightNode.fillColor = .clear
        self.highlightNode.lineWidth = 2
        self.highlightNode.glowWidth = 5
        self.highlightNode.zPosition = -0.1
        self.highlightNode.run(.fadeAlpha(to: self.effect == .highlight ? 1 : 0, duration: 0.2))
    }
    
    func updateFadeNode() {
        self.fadeNode.path = CGPath(roundedRect: CGRect(centered: self.size), cornerWidth: 5, cornerHeight: 5, transform: nil)
        self.fadeNode.lineWidth = 0
        self.fadeNode.fillColor = .init(white: 0, alpha: 0.3)
        self.fadeNode.zPosition = 0.1
        self.fadeNode.run(.fadeAlpha(to: self.effect == .fade ? 1 : 0, duration: 0.2))
    }
    
    func flip(cardValue: Int? = nil) async {
        await self.run(self.flipAction(cardValue: cardValue))
        self.cardValue = cardValue
    }
    
    func flipAction(cardValue: Int? = nil) -> SKAction {
        if cardValue != self.cardValue {
            return SKAction.group([
                SKAction.playSoundFileNamed("Flip Card 3.wav", waitForCompletion: false),
                SKAction.customAction(withDuration: 0.15) { [self] _, elapsed in
                    let t = min(elapsed / CGFloat(0.15), 1)
                    let angle = .pi * t * t * (3 - 2 * t)  // ease in and out
                    let pastHalfway = angle >= .pi / 2
                    if pastHalfway { self.cardValue = cardValue }
                    self.warpGeometry = tilt(x: 0, y: pastHalfway ? angle - .pi : angle, size: size)
                }
            ])
        } else {
            return SKAction()
        }
    }
}
