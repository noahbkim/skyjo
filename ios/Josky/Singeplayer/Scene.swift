import GameplayKit
import SpriteKit
import SwiftUI

class SingleplayerScene: SKScene, Configurable {
    var game: Game = Game(playerCount: 2)
    var rng: RandomNumberGenerator = SystemRandomNumberGenerator()
    var models: [Model] = []
    var activeTask: Task<Void, Never>? = nil
    
    enum CardLocation: Hashable, Equatable {
        case discardPile
        case drawPile
        case draw
        case finger(playerIndex: Int, fingerIndex: Int)
    }
    
    struct CardDrag: Equatable {
        let cardLocation: CardLocation
        let cardNode: CardNode
        let touchLocation: CGPoint
    }
    
    var playerNodes: [PlayerNode] = [PlayerNode(), PlayerNode()]
    var cardNodes: [CardLocation: CardNode] = [:]
    var cardDrag: CardDrag? = nil
    
    var controlsOutlineNode: SKShapeNode = SKShapeNode()
    var menuNode: SKShapeNode = SKShapeNode()
    var discardPileOutlineNode: SKShapeNode = SKShapeNode()
    var drawPileNode: CardNode = CardNode()
    var drawOutlineNode: SKShapeNode = SKShapeNode()
    
    var tapGestureRecognizer: UITapGestureRecognizer = UITapGestureRecognizer()
    var panGestureRecognizer: UIPanGestureRecognizer = UIPanGestureRecognizer()
    let impactFeedbackGenerator: UIImpactFeedbackGenerator = UIImpactFeedbackGenerator()
    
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
    
    override init(size: CGSize) {
        super.init(size: size)
        self.tapGestureRecognizer = UITapGestureRecognizer(target: self, action: #selector(handleTap(_:)))
        self.panGestureRecognizer = UIPanGestureRecognizer(target: self, action: #selector(handlePan(_:)))
        self.isUserInteractionEnabled = true
        self.playerNodes.forEach { self.addChild($0) }
        self.cardNodes.forEach{ self.addChild($1) }
        self.addChild(self.controlsOutlineNode)
        self.addChild(self.menuNode)
        self.addChild(self.discardPileOutlineNode)
        self.addChild(self.drawPileNode)
        self.addChild(self.drawOutlineNode)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }
    
    override func sceneDidLoad() {
        super.sceneDidLoad()
        self.update()
        do { try self.models = [Model()] }
        catch { preconditionFailure("failed to load model: \(error)") }
    }
    
    override func didMove(to view: SKView) {
        super.didMove(to: view)
        self.layout()
        view.addGestureRecognizer(self.tapGestureRecognizer)
        view.addGestureRecognizer(self.panGestureRecognizer)
    }
    
    override func willMove(from view: SKView) {
        view.removeGestureRecognizer(self.tapGestureRecognizer)
        view.removeGestureRecognizer(self.panGestureRecognizer)
    }

    override func didChangeSize(_ oldSize: CGSize) {
        super.didChangeSize(oldSize)
        self.layout()
    }
    
    @objc func handleTap(_ sender: UITapGestureRecognizer) {
        guard let view = self.view else { return }
        let location = self.convertPoint(fromView: sender.location(in: view))
        self.didTap(sender, at: location)
    }
    
    @objc func handlePan(_ sender: UIPanGestureRecognizer) {
        guard let view = self.view else { return }
        let location = self.convertPoint(fromView: sender.location(in: view))
        switch sender.state {
        case .began: self.panBegan(sender, at: location - sender.translation(in: view))
        case .changed: self.panChanged(sender, at: location)
        case .ended: self.panEnded(sender, at: location)
        case .cancelled: self.panCancelled(sender, at: location)
        default: break
        }
    }
    
    func didTap(_ sender: UITapGestureRecognizer, at location: CGPoint) {
        switch self.game.state {
        case .revealDiscard:
            if self.computeDrawPileRect().contains(location) {
                self.dealAndRevealDiscard()
            }
        case .revealFirstCard, .revealSecondCard:
            guard let (cardLocation, cardNode) = self.getCard(at: location) else { return }
            if case .finger(self.game.playerIndex, let fingerIndex) = cardLocation {
                self.revealCard(fingerIndex: fingerIndex, cardNode: cardNode)
            }
        default: break
        }
    }
    
    func panBegan(_ sender: UIPanGestureRecognizer, at location: CGPoint) {
        guard self.cardDrag == nil else { return }
        guard self.activeTask == nil else { return }
        if let (cardLocation, cardNode) = self.getCard(at: location) {
            cardNode.move(toParent: self)
            cardNode.zPosition = 5
            let touchLocation = cardNode.convert(location, from: self)
            self.cardDrag = CardDrag(cardLocation: cardLocation, cardNode: cardNode, touchLocation: touchLocation)
        }
    }
    
    func panChanged(_ sender: UIPanGestureRecognizer, at location: CGPoint) {
        if let cardDrag = self.cardDrag  {
            cardDrag.cardNode.position = location - cardDrag.touchLocation
        }
    }
    
    func panEnded(_ sender: UIPanGestureRecognizer, at location: CGPoint) {
        if let cardDrag = self.cardDrag {
            self.cardDrag = nil
            Task { await self.moveCard(cardDrag.cardLocation, to: cardDrag.cardLocation) }
        }
    }
    
    func panCancelled(_ sender: UIPanGestureRecognizer, at location: CGPoint) {
        if let cardDrag = self.cardDrag {
            self.cardDrag = nil
            Task { await self.moveCard(cardDrag.cardLocation, to: cardDrag.cardLocation) }
        }
    }
    
    func revealCard(fingerIndex: Int, cardNode: CardNode) {
        guard self.activeTask == nil else { return }
        
        let cardValueIndex = self.game.pickRandomDraw(using: &self.rng)
        let cardValue = self.game.rules.cardValues[cardValueIndex]
        
        if self.game.state == .revealFirstCard {
            do { try self.game.revealFirstCard(fingerIndex: fingerIndex, cardValueIndex: cardValueIndex) }
            catch { preconditionFailure("failed to reveal card \(cardValueIndex): \(error)") }
        } else {
            do { try self.game.revealSecondCard(fingerIndex: fingerIndex, cardValueIndex: cardValueIndex) }
            catch { preconditionFailure("failed to reveal card \(cardValueIndex): \(error)") }
        }
        
        self.activeTask = Task {
            defer { self.activeTask = nil }
            
            await cardNode.flip(cardValue: cardValue)
            await self.hint()
        }
    }
    
    func dealAndRevealDiscard() {
        guard self.activeTask == nil else { return }
        
        let cardValueIndex = self.game.pickRandomDraw(using: &self.rng)
        let cardValue = self.game.rules.cardValues[cardValueIndex]
        do { try self.game.revealDiscard(cardValueIndex: cardValueIndex) }
        catch { preconditionFailure("failed to reveal discard \(cardValueIndex): \(error)") }
        
        self.activeTask = Task {
            defer { self.activeTask = nil }
            
            for playerIndex in 0..<self.game.playerCount {
                for fingerIndex in 0..<self.game.rules.handFingerCount {
                    let _ = self.createDrawPileCard()
                    await self.moveCard(
                        .drawPile,
                        to: .finger(playerIndex: playerIndex, fingerIndex: fingerIndex),
                        with: [SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)]
                    )
                }
            }
            
            let discardNode = self.createDrawPileCard()
            await self.moveCard(
                .drawPile,
                to: .discardPile,
                with: [
                    discardNode.flipAction(cardValue: cardValue),
                    SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
                ]
            )
            
            let _ = self.createDrawPileCard()
            await self.hint()
        }
    }
    
    func createDrawPileCard() -> CardNode {
        if let cardNode = self.cardNodes[.drawPile] {
            return cardNode
        } else {
            let cardNode = CardNode()
            cardNode.size = self.cardSize
            cardNode.position = self.computeDrawPilePosition()
            self.cardNodes[.drawPile] = cardNode
            self.addChild(cardNode)
            return cardNode
        }
    }
    
    func moveCard(_ from: CardLocation, to: CardLocation, with actions: [SKAction] = []) async {
        guard let fromCardNode = self.cardNodes.removeValue(forKey: from) else { return }
        let toCardNode = self.cardNodes.updateValue(fromCardNode, forKey: to)

        let parent: SKNode
        let position: CGPoint
        switch to {
        case .discardPile:
            parent = self
            position = self.computeDiscardPilePosition()
        case .drawPile:
            parent = self
            position = self.computeDrawPilePosition()
        case .draw:
            parent = self
            position = self.computeDrawPosition()
        case .finger(let playerIndex, let fingerIndex):
            parent = self.playerNodes[playerIndex]
            position = self.playerNodes[playerIndex].computeCardPosition(forIndex: fingerIndex)
        }
        
        fromCardNode.zPosition = 5
        fromCardNode.move(toParent: parent)
        
        var action = SKAction.move(to: position, duration: 0.15)
        action.timingMode = .easeInEaseOut
        if !actions.isEmpty {
            action = SKAction.group([action] + actions)
        }
        
        await fromCardNode.run(action)
        fromCardNode.zPosition = 1
        
        toCardNode?.removeFromParent()
    }
    
    func getCard(at location: CGPoint) -> (CardLocation, CardNode)? {
        for (cardLocation, cardNode) in self.cardNodes {
            let relativeLocation = cardNode.convert(location, from: self)
            if CGRect(centered: self.cardSize).contains(relativeLocation) {
                return (cardLocation, cardNode)
            }
        }
        return nil
    }
    
    func getRect(for cardLocation: CardLocation) -> CGRect {
        switch cardLocation {
        case .discardPile: return self.computeDiscardPileRect()
        case .drawPile: return self.computeDrawPileRect()
        case .draw: return self.computeDrawRect()
        case .finger(let playerIndex, let fingerIndex):
            return self.playerNodes[playerIndex].computeCardRect(forIndex: fingerIndex)
        }
    }
    
    func checkCards() async {
        for (playerIndex, player) in self.game.players.enumerated() {
            for (fingerIndex, finger) in player.hand.fingers.enumerated() {
                let cardNode = self.cardNodes[.finger(playerIndex: playerIndex, fingerIndex: fingerIndex)]
                switch finger {
                case .hidden:
                    assert(cardNode != nil && cardNode!.cardValue == nil)
                case .revealed(let card):
                    assert(cardNode != nil && cardNode!.cardValue == card.value)
                case .cleared:
                    assert(cardNode == nil)
                }
            }
        }
        
        if self.game.state != .revealDiscard {
            assert(self.cardNodes[.discardPile] != nil)
        }
        
        if self.game.state == .discardDrawAndRevealOrReplaceWithDraw {
            assert(self.cardNodes[.draw] != nil)
        }
    }
    
    func hint() async {
        guard self.game.playerIndex == 0 else {
            for cardNode in self.cardNodes.values {
                cardNode.effect = nil
            }
            return
        }
        
        if self.game.state == .revealFirstCard || self.game.state == .revealSecondCard {
            if self.cardDrag == nil {
                for (cardLocation, cardNode) in self.cardNodes {
                    if case .finger(self.game.playerIndex, _) = cardLocation, cardNode.cardValue == nil {
                        cardNode.effect = .highlight
                    } else {
                        cardNode.effect = nil
                    }
                }
            }
        }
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
    
    func computeDiscardPilePosition() -> CGPoint {
        let cardSize = self.cardSize
        let width = (cardSize.width + self.margin) * 4 + self.margin
        let originX = -width / 2 + self.margin
        let controlsPosition = self.computeControlsPosition()
        return controlsPosition + CGPoint(x: originX + (cardSize.width + self.margin) + cardSize.width / 2, y: 0)
    }
    
    func computeDiscardPileRect() -> CGRect {
        return CGRect(centered: self.cardSize) + self.computeDiscardPilePosition()
    }
    
    func updateDiscardPileOutlineNode() {
        let rect = CGRect(centered: self.cardSize).insetBy(dx: 1, dy: 1)
        let path = CGPath(roundedRect: rect, cornerWidth: self.cornerRadius, cornerHeight: self.cornerRadius, transform: nil)
        self.discardPileOutlineNode.path = path.copy(dashingWithPhase: 0, lengths: [7, 5])
        self.discardPileOutlineNode.strokeColor = UIColor(white: 1, alpha: 0.5)
        self.discardPileOutlineNode.lineWidth = 2
        self.discardPileOutlineNode.position = self.computeDiscardPilePosition()
    }
    
    func computeDrawPilePosition() -> CGPoint {
        let cardSize = self.cardSize
        let width = (cardSize.width + self.margin) * 4 + self.margin
        let originX = -width / 2 + self.margin
        let controlsPosition = self.computeControlsPosition()
        return controlsPosition + CGPoint(x: originX + 2 * (cardSize.width + self.margin) + cardSize.width / 2, y: 0)
    }
    
    func computeDrawPileRect() -> CGRect {
        CGRect(centered: self.cardSize) + self.computeDrawPilePosition()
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
    
    func computeDrawRect() -> CGRect {
        CGRect(centered: self.cardSize) + self.computeDrawPosition()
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
