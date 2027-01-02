import SpriteKit

class PlayerNode: SKShapeNode, Configurable, Rectangular {
    var nameNode: SKLabelNode = SKLabelNode()
    var scoreNode: SKLabelNode = SKLabelNode()
    var cardNodes: [CardNode?] = []
    
    enum Orientation: Equatable {
        case InfoAbove
        case InfoBelow
    }
    
    var size: CGSize { get { self.options.handSize } set { self.options.handSize = newValue } }
    struct Options: Equatable {
        var name: String = "Player"
        var gameScore: Int = 0
        var handScore: Int = 0
        var orientation: Orientation = .InfoAbove
        var handSize: CGSize = CGSize()
        var infoSize: CGSize = CGSize()
        var cardSize: CGSize = CGSize()
        var handRowCount: Int = 3
        var handColumnCount: Int = 4
        var handCardCount: Int { self.handRowCount * self.handColumnCount }
        var margin: CGFloat = CGFloat()
        var theme: Theme = Theme()
    }
    
    var options: Options = Options() {
        didSet {
            guard self.options != oldValue else { return }
            self.update()
        }
    }
    
    override init() {
        super.init()
        self.addChild(self.nameNode)
        self.addChild(self.scoreNode)
        self.update()
    }
    
    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }
    
    func getFirstCard(touchedBy touches: Set<UITouch>) -> (Int, CardNode, UITouch)? {
        for (fingerIndex, cardNode) in self.cardNodes.enumerated() {
            guard let cardNode = cardNode else { continue }
            if let touch = touches.first(where: cardNode.contains) {
                return (fingerIndex, cardNode, touch)
            }
        }
        return nil
    }
    
    func computeCardPosition(forIndex index: Int, transpose: Bool = false) -> CGPoint {
        let cardSize = self.cardSize
        let handColumnCount = CGFloat(self.handColumnCount)
        let handRowCount = CGFloat(self.handRowCount)
        let width = cardSize.width * handColumnCount + self.margin * (handColumnCount + 1)
        let height = cardSize.height * handRowCount + self.margin * (handRowCount + 1)
        let columnIndex = index / self.handRowCount
        let rowIndex = index % self.handRowCount
        
        return CGPoint(x: -width / 2, y: -height / 2)
            + CGPoint(x: self.margin, y: self.margin)
            + CGPoint(
                x: CGFloat(columnIndex) * (cardSize.width + self.options.margin),
                y: (handRowCount - 1 - CGFloat(rowIndex)) * (cardSize.height + self.options.margin),
            )
            + CGPoint(x: cardSize.width / 2, y: cardSize.height / 2)
    }
        
    func update() {
        self.path = self.computePath()
        self.lineWidth = 0
        self.fillColor = .init(white: 0, alpha: 0.2)
        self.updateNameNode()
        self.updateScoreNode()
        for _ in self.cardNodes.count..<self.options.handCardCount {  // ?
            self.cardNodes.append(nil)
        }
        for (i, cardNode) in self.cardNodes.enumerated() {
            if let cardNode = cardNode {
                cardNode.size = self.cardSize
                cardNode.position = self.computeCardPosition(forIndex: i)
            }
        }
        self.theme.stylePlayer(playerNode: self)
    }
        
    func updateNameNode() {
        self.nameNode.text = self.name
        self.nameNode.fontName = "HelveticaNeue"
        if case .InfoAbove = self.orientation {
            self.nameNode.fontSize = 30
            self.nameNode.horizontalAlignmentMode = .right
            self.nameNode.verticalAlignmentMode = .top
            self.nameNode.position.x = self.handSize.width / 2 - self.margin
            self.nameNode.position.y = self.handSize.height / 2 + self.infoSize.height - self.margin
        } else if case .InfoBelow = self.orientation {
            self.nameNode.fontSize = 30
            self.nameNode.horizontalAlignmentMode = .left
            self.nameNode.verticalAlignmentMode = .top
            self.nameNode.position.x = -self.handSize.width / 2 + self.margin
            self.nameNode.position.y = -self.handSize.height / 2 - self.margin - self.margin
        }
    }
    
    func updateScoreNode() {
        self.scoreNode.text = "Game: \(self.gameScore)  Visible: \(self.handScore)"
        self.scoreNode.fontName = "HelveticaNeue"
        if case .InfoAbove = self.orientation {
            self.scoreNode.fontSize = 16
            self.scoreNode.horizontalAlignmentMode = .right
            self.scoreNode.verticalAlignmentMode = .bottom
            self.scoreNode.position.x = self.handSize.width / 2 - self.margin
            self.scoreNode.position.y = self.handSize.height / 2 + self.margin + self.margin
        } else if case .InfoBelow = self.orientation {
            self.scoreNode.fontSize = 16
            self.scoreNode.horizontalAlignmentMode = .left
            self.scoreNode.verticalAlignmentMode = .bottom
            self.scoreNode.position.x = -self.handSize.width / 2 + self.margin
            self.scoreNode.position.y = -self.handSize.height / 2 - self.infoSize.height + self.margin
        }
    }
    
    func computePath() -> CGMutablePath {
        let handRect = CGRect(centered: self.handSize)
        var infoRect = CGRect(centered: self.infoSize)
        
        let path = CGMutablePath()
        let radius = 5.0
        path.move(to: handRect.topLeft + CGPoint(x: radius, y: 0))
        
        if case .InfoAbove = self.orientation {
            infoRect.origin.x += (self.margin + infoRect.width) / 2
            infoRect.origin.y += handRect.height / 2 + infoRect.height / 2
            path.addArc(tangent1End: infoRect.bottomLeft, tangent2End: infoRect.topLeft, radius: radius)
            path.addArc(tangent1End: infoRect.topLeft, tangent2End: infoRect.topRight, radius: radius)
            path.addArc(tangent1End: infoRect.topRight, tangent2End: infoRect.bottomRight, radius: radius)
            path.addLine(to: infoRect.bottomRight)
        } else {
            path.addArc(tangent1End: handRect.topRight, tangent2End: handRect.bottomRight, radius: radius)
        }
        
        path.addArc(tangent1End: handRect.bottomRight, tangent2End: handRect.bottomLeft, radius: radius)
        
        if case .InfoBelow = self.orientation {
            infoRect.origin.x -= (self.margin + infoRect.width) / 2
            infoRect.origin.y -= handRect.height / 2 + infoRect.height / 2
            path.addArc(tangent1End: infoRect.topRight, tangent2End: infoRect.bottomRight, radius: radius)
            path.addArc(tangent1End: infoRect.bottomRight, tangent2End: infoRect.bottomLeft, radius: radius)
            path.addArc(tangent1End: infoRect.bottomLeft, tangent2End: infoRect.topLeft, radius: radius)
            path.addLine(to: infoRect.topLeft)
        } else {
            path.addArc(tangent1End: handRect.bottomLeft, tangent2End: handRect.topLeft, radius: radius)
        }
        
        path.addArc(tangent1End: handRect.topLeft, tangent2End: handRect.topRight, radius: radius)
        path.closeSubpath()
        return path
    }
}
