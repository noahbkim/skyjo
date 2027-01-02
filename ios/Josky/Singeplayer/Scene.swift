import GameplayKit
import SpriteKit
import SwiftUI

class SingleplayerScene: SKScene, Configurable {
    var playerNodes: [PlayerNode] = [PlayerNode(), PlayerNode()]
    var controlsOutlineNode: SKShapeNode = SKShapeNode()
    var menuNode: SKShapeNode = SKShapeNode()
    var drawPileNode: CardNode = CardNode()
    var discardPileOutlineNode: SKShapeNode = SKShapeNode()
    var discardNode: CardNode? = nil
    var drawOutlineNode: SKShapeNode = SKShapeNode()
    var drawNode: CardNode? = nil
    let impactFeedbackGenerator = UIImpactFeedbackGenerator()
    
    var activeTask: Task<Void, Never>? = nil
    
    var models: [Model] = []

    struct Options: Equatable {
        var tableRect: CGRect = CGRect()
        var playerHandSize: CGSize = CGSize()
        var playerInfoSize: CGSize = CGSize()
        var controlsSize: CGSize = CGSize()
        var cardSize: CGSize = CGSize()
        var cornerRadius: CGFloat = 5.0
        var margin: CGFloat = 0.0
        var theme: Theme = Theme()
    }
    
    var options: Options = Options() {
        didSet {
            guard self.options != oldValue else { return }
            self.update()
        }
    }
    
    var controller: SingleplayerController = StartSingleplayerController(
        game: Game(playerCount: 2),
        rng: SystemRandomNumberGenerator(),
    ) {
        willSet { self.controller.didExit(self) }
        didSet { self.controller.didEnter(self) }
    }
    
    override init(size: CGSize) {
        super.init(size: size)
        self.isUserInteractionEnabled = true
        self.playerNodes.forEach { self.addChild($0) }
        self.addChild(self.controlsOutlineNode)
        self.addChild(self.menuNode)
        self.addChild(self.drawPileNode)
        self.addChild(self.discardPileOutlineNode)
        self.addChild(self.drawOutlineNode)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }
    
    override func sceneDidLoad() {
        super.sceneDidLoad()
        self.controller.didEnter(self)
        self.update()
        do { try self.models = [Model()] }
        catch { preconditionFailure("failed to load model: \(error)") }
    }
    
    override func didMove(to view: SKView) {
        super.didMove(to: view)
        self.layout()
    }

    override func didChangeSize(_ oldSize: CGSize) {
        super.didChangeSize(oldSize)
        self.layout()
    }
    
    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        super.touchesEnded(touches, with: event)
        self.controller.touchesBegan(self, touches, with: event)
    }
    
    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        super.touchesMoved(touches, with: event)
        self.controller.touchesMoved(self, touches, with: event)
    }
    
    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        super.touchesEnded(touches, with: event)
        self.controller.touchesEnded(self, touches, with: event)
    }
    
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        super.touchesCancelled(touches, with: event)
        self.controller.touchesCancelled(self, touches, with: event)
    }
    
    func createDraw() -> CardNode {
        let cardNode = CardNode()
        cardNode.size = self.cardSize
        cardNode.position = self.computeDrawPilePosition()
        cardNode.zPosition = 5
        self.addChild(cardNode)
        return cardNode
    }
    
    func layout() {
        // Estimate a 16-20 pt margin for the contents of the game based on device size.
        let shortSide = min(self.size.width, self.size.height)
        let screenMargin = min(max(shortSide * 0.04, 16), 32).rounded()
        
        // Shrink our screen bounding box by the margin or the safe area.
        let safeAreaInsets = self.safeAreaInsets
        let marginLeft = max(screenMargin, safeAreaInsets.left)
        let marginBottom = max(screenMargin, safeAreaInsets.bottom)
        let marginRight = max(screenMargin, safeAreaInsets.right)
        let marginTop = max(screenMargin, safeAreaInsets.top)
        let tableRect = CGRect(
            x: 0 + marginLeft,
            y: 0 + marginBottom,
            width: self.size.width - marginLeft - marginRight,
            height: self.size.height - marginBottom - marginTop,
        )
  
        // Compute our grid layout based on a 5x7 unit card.
        let marginUnits = 0.7
        let cardWidthUnits = 5.0
        let cardHeightUnits = 7.0
        let handColumnCount = Double(self.playerNodes[0].handColumnCount)
        let handRowCount = Double(self.playerNodes[0].handRowCount)
        let widthUnitsToPoints = tableRect.width / (
            // Need at least four cards for the controls & piles
            max(4, handColumnCount) * (cardWidthUnits + marginUnits) + marginUnits
        )
        let playerInfoHeightUnits = 5.5 + marginUnits
        let playerHandHeightUnits = handRowCount * (cardHeightUnits + marginUnits) + marginUnits
        let controlsHeightUnits = marginUnits + cardHeightUnits + marginUnits
        let heightUnitsToPoints = tableRect.height / (
            playerHandHeightUnits
            + playerInfoHeightUnits + marginUnits
            + playerHandHeightUnits
            + marginUnits
            + controlsHeightUnits
        )
        
        let minUnitsToPoints = min(widthUnitsToPoints, heightUnitsToPoints)
        let margin = marginUnits * minUnitsToPoints
        self.options = .init(
            tableRect: tableRect,
            playerHandSize: CGSize(width: tableRect.width, height: playerHandHeightUnits * heightUnitsToPoints),
            playerInfoSize: CGSize(width: (tableRect.width - margin) / 2, height: playerInfoHeightUnits * heightUnitsToPoints),
            controlsSize: CGSize(width: tableRect.width, height: controlsHeightUnits * heightUnitsToPoints),
            cardSize: CGSize(width: 5 * minUnitsToPoints, height: 7 * minUnitsToPoints),
            cornerRadius: self.options.cornerRadius,
            margin: margin,
            theme: self.options.theme,
        )
    }

    func update() {
        self.theme.styleScene(scene: self)
        self.updateUserPlayerNode(self.playerNodes[0])
        for (i, opponentPlayerNode) in self.playerNodes.enumerated().dropFirst() {
            self.updateOpponentPlayerNode(opponentPlayerNode, playerIndex: i)
        }
        self.updateControlsOutlineNode()
        self.updateMenuNode()
        self.updateDiscardPileOutlineNode()
        self.updateDrawPileNode()
        self.updateDrawOutlineNode()
    }
    
    func updatePlayerNode(_ playerNode: PlayerNode) {
        playerNode.handSize = self.playerHandSize
        playerNode.infoSize = self.playerInfoSize
        playerNode.cardSize = self.cardSize
        playerNode.margin = self.margin
        playerNode.theme = self.theme
    }
    
    func updateUserPlayerNode(_ playerNode: PlayerNode) {
        self.updatePlayerNode(playerNode)
        playerNode.orientation = .InfoAbove
        playerNode.name = "Player"
        playerNode.origin = CGPoint(
            x: self.tableRect.minX,
            y: self.tableRect.minY + self.controlsSize.height + self.margin,
        )
    }
    
    func updateOpponentPlayerNode(_ playerNode: PlayerNode, playerIndex: Int) {
        self.updatePlayerNode(playerNode)
        playerNode.orientation = .InfoBelow
        playerNode.name = "AI"
        playerNode.origin = CGPoint(
            x: self.tableRect.minX + self.frame.width * CGFloat(playerIndex - 1),
            y: self.tableRect.maxY - self.playerHandSize.height
        )
    }
    
    func computeControlsPosition() -> CGPoint {
        self.tableRect.origin + CGPoint(reinterpret: self.controlsSize) / 2
    }
    
    func updateControlsOutlineNode() {
        self.controlsOutlineNode.lineWidth = 0
        self.controlsOutlineNode.fillColor = .init(white: 0, alpha: 0.2)
        self.controlsOutlineNode.position = self.computeControlsPosition()
        self.controlsOutlineNode.path = CGPath(
            roundedRect: CGRect(centered: self.controlsSize),
            cornerWidth: self.cornerRadius,
            cornerHeight: self.cornerRadius,
            transform: nil,
        )
    }

    func computeUpdateMenuPosition() -> CGPoint {
        let cardSize = self.cardSize
        let width = (cardSize.width + self.margin) * 4 + self.margin
        let originX = -width / 2 + self.margin
        let controlsPosition = self.computeControlsPosition()
        return controlsPosition + CGPoint(x: originX + cardSize.width / 2, y: 0)
    }
    
    func updateMenuNode() {
        let rect = CGRect(centered: self.cardSize).insetBy(dx: 1, dy: 1)
        self.menuNode.path = CGPath(roundedRect: rect, cornerWidth: self.cornerRadius, cornerHeight: self.cornerRadius, transform: nil)
        self.menuNode.strokeColor = UIColor(white: 1, alpha: 0.5)
        self.menuNode.lineWidth = 2
        self.menuNode.position = self.computeUpdateMenuPosition()
        self.menuNode.zPosition = 1
    }
    
    func computeDiscardPosition() -> CGPoint {
        let cardSize = self.cardSize
        let width = (cardSize.width + self.margin) * 4 + self.margin
        let originX = -width / 2 + self.margin
        let controlsPosition = self.computeControlsPosition()
        return controlsPosition + CGPoint(x: originX + (cardSize.width + self.margin) + cardSize.width / 2, y: 0)
    }
    
    func updateDiscardPileOutlineNode() {
        let rect = CGRect(centered: self.cardSize).insetBy(dx: 1, dy: 1)
        let path = CGPath(roundedRect: rect, cornerWidth: self.cornerRadius, cornerHeight: self.cornerRadius, transform: nil)
        self.discardPileOutlineNode.path = path.copy(dashingWithPhase: 0, lengths: [7, 5])
        self.discardPileOutlineNode.strokeColor = UIColor(white: 1, alpha: 0.5)
        self.discardPileOutlineNode.lineWidth = 2
        self.discardPileOutlineNode.position = self.computeDiscardPosition()
}
    
    func computeDrawPilePosition() -> CGPoint {
        let cardSize = self.cardSize
        let width = (cardSize.width + self.margin) * 4 + self.margin
        let originX = -width / 2 + self.margin
        let controlsPosition = self.computeControlsPosition()
        return controlsPosition + CGPoint(x: originX + 2 * (cardSize.width + self.margin) + cardSize.width / 2, y: 0)
    }
    
    func updateDrawPileNode() {
        self.drawPileNode.size = self.cardSize
        self.drawPileNode.position = self.computeDrawPilePosition()
        self.drawPileNode.zPosition = 1
    }
    
    func computeDrawPosition() -> CGPoint {
        let cardSize = self.cardSize
        let width = (cardSize.width + self.margin) * 4 + self.margin
        let originX = -width / 2 + self.margin
        let controlsPosition = self.computeControlsPosition()
        return controlsPosition + CGPoint(x: originX + 3 * (cardSize.width + self.margin) + cardSize.width / 2, y: 0)
    }
    
    func updateDrawOutlineNode() {
        let rect = CGRect(centered: self.cardSize).insetBy(dx: 1, dy: 1)
        let path = CGPath(roundedRect: rect, cornerWidth: self.cornerRadius, cornerHeight: self.cornerRadius, transform: nil)
        self.drawOutlineNode.path = path.copy(dashingWithPhase: 0, lengths: [7, 5])
        self.drawOutlineNode.strokeColor = UIColor(white: 1, alpha: 0.5)
        self.drawOutlineNode.lineWidth = 2
        self.drawOutlineNode.position = self.computeDrawPosition()
    }
}
