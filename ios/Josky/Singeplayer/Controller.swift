//import SpriteKit
//import UIKit
//
//import Skyjo
//
//class SingleplayerController {
//    var game: Game
//    var rng: RandomNumberGenerator
//
//    func didEnter(_ scene: SingleplayerScene) {}
//    func didExit(_ scene: SingleplayerScene) {}
//    
//    func touchesEnded(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {}
//    func touchesMoved(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {}
//    func touchesBegan(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {}
//    func touchesCancelled(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {}
//        
//    init(game: Game, rng: RandomNumberGenerator) {
//        self.game = game
//        self.rng = rng
//    }
//    
//    func score(_ scene: SingleplayerScene) {
//        for playerIndex in 0..<self.game.playerCount {
//            let playerNode = scene.playerNodes[playerIndex]
//            playerNode.gameScore = self.game.players[playerIndex].score
//            playerNode.handScore = self.game.players[playerIndex].hand.score
//        }
//    }
//    
//    func shuffle(_ scene: SingleplayerScene) async {
//        // Return all cards to the deck (then delete them).
//        for playerNode in scene.playerNodes {
//            for fingerIndex in 0..<self.game.rules.handFingerCount {
//                if let cardNode = playerNode.cardNodes[fingerIndex] {
//                    playerNode.cardNodes[fingerIndex] = nil
//                    cardNode.move(toParent: scene)
//                    await cardNode.run(SKAction.group([
//                        cardNode.flipAction(),
//                        SKAction.move(to: scene.computeDrawPilePosition(), duration: 0.1),
//                        SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                    ]))
//                    cardNode.removeFromParent()
//                }
//            }
//        }
//        
//        // Return the discard to the deck, if present.
//        if let discardNode = scene.discardNode {
//            await discardNode.run(SKAction.group([
//                discardNode.flipAction(),
//                SKAction.move(to: scene.computeDrawPilePosition(), duration: 0.1),
//            ]))
//        }
//        
//        // Return the draw to the deck, if present.
//        if let drawNode = scene.drawNode {
//            await drawNode.run(SKAction.group([
//                drawNode.flipAction(),
//                SKAction.move(to: scene.computeDrawPilePosition(), duration: 0.1),
//            ]))
//        }
//        
//        self.game = Game(playerCount: self.game.playerCount)
//        scene.controller = StartSingleplayerController(game: self.game, rng: self.rng)
//    }
//}
//
//class StartSingleplayerController: SingleplayerController {
//    override func didEnter(_ scene: SingleplayerScene) {
//        scene.drawPileNode.effect = .highlight
//    }
//    
//    override func didExit(_ scene: SingleplayerScene) {
//        scene.drawPileNode.effect = nil
//        self.score(scene)
//    }
//    
//    override func touchesEnded(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {
//        guard scene.activeTask == nil else { return }
//        if let touch = touches.first(where: scene.drawPileNode.contains) {
//            scene.drawPileNode.effect = nil
//            scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.deal(scene)
//            }
//        } else if let touch = touches.first(where: scene.menuNode.contains) {
//            scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.shuffle(scene)
//            }
//        }
//    }
//    
//    func deal(_ scene: SingleplayerScene) async {
//        // Return all cards to the deck (then delete them).
//        for playerNode in scene.playerNodes {
//            for fingerIndex in 0..<self.game.rules.handFingerCount {
//                if let cardNode = playerNode.cardNodes[fingerIndex] {
//                    playerNode.cardNodes[fingerIndex] = nil
//                    cardNode.move(toParent: scene)
//                    await cardNode.run(SKAction.group([
//                        cardNode.flipAction(),
//                        SKAction.move(to: scene.computeDrawPilePosition(), duration: 0.1),
//                        SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                    ]))
//                    cardNode.removeFromParent()
//                }
//            }
//        }
//
//        // Return the discard to the deck, if present.
//        if let discardNode = scene.discardNode {
//            await discardNode.run(SKAction.group([
//                discardNode.flipAction(),
//                SKAction.move(to: scene.computeDrawPilePosition(), duration: 0.1),
//            ]))
//        }
//
//        // Return the draw to the deck, if present.
//        if let drawNode = scene.drawNode {
//            await drawNode.run(SKAction.group([
//                drawNode.flipAction(),
//                SKAction.move(to: scene.computeDrawPilePosition(), duration: 0.1),
//            ]))
//        }
//        
//        // Deal cards to all players. TODO: for more than two players, rotate in player hand.
//        for playerNode in scene.playerNodes {
//            for fingerIndex in 0..<self.game.rules.handFingerCount {
//                let cardNode = scene.createDraw()
//                cardNode.move(toParent: playerNode)
//                playerNode.cardNodes[fingerIndex] = cardNode
//                await cardNode.run(SKAction.group([
//                    SKAction.move(to: playerNode.computeCardPosition(forIndex: fingerIndex), duration: 0.1),
//                    SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                ]))
//                cardNode.zPosition = 1
//            }
//        }
//        
//        // Reveal the discard.
//        let discardValueIndex = self.game.pickRandomDraw(using: &self.rng)
//        let discardNode = scene.createDraw()
//        scene.discardNode = discardNode
//        await discardNode.run(SKAction.group([
//            SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//            discardNode.flipAction(cardValue: self.game.rules.cardValues[discardValueIndex]),
//        ]))
//        
//        // Update internal state.
//        do { try self.game.revealDiscard(cardValueIndex: discardValueIndex) }
//        catch { preconditionFailure("failed to reveal discard: \(error)") }
//        
//        scene.controller = RevealCardSingleplayerController(game: self.game, rng: self.rng)
//    }
//}
//
//class RevealCardSingleplayerController: SingleplayerController {
//    override func didEnter(_ scene: SingleplayerScene) {
//        for cardNode in scene.playerNodes[self.game.playerIndex].cardNodes {
//            guard let cardNode = cardNode else { continue }
//            if cardNode.cardValue == nil {
//                cardNode.effect = .highlight
//            }
//        }
//        
//        if self.game.playerIndex > 0 {
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.playAsModel(scene)
//            }
//        }
//    }
//    
//    override func didExit(_ scene: SingleplayerScene) {
//        self.score(scene)
//    }
//    
//    override func touchesEnded(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {
//        guard scene.activeTask == nil else { return }
//        
//        let playerNode = scene.playerNodes[self.game.playerIndex]
//        if let (fingerIndex, cardNode, touch) = playerNode.getFirstCard(touchedBy: touches) {
//            if cardNode.cardValue == nil {
//                scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//                scene.activeTask = Task {
//                    defer { scene.activeTask = nil }
//                    await self.revealCard(scene, fingerIndex: fingerIndex, cardNode: cardNode)
//                }
//            }
//        } else if let touch = touches.first(where: scene.menuNode.contains) {
//            scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.shuffle(scene)
//            }
//        }
//    }
//    
//    func revealCard(_ scene: SingleplayerScene, fingerIndex: Int, cardNode: CardNode) async {
//        let cardValueIndex = self.game.pickRandomHidden(using: &self.rng)
//        let cardValue = self.game.rules.cardValues[cardValueIndex]
//        await cardNode.flip(cardValue: cardValue)
//        
//        for cardNode in scene.playerNodes[self.game.playerIndex].cardNodes {
//            guard let cardNode = cardNode else { continue }
//            cardNode.effect = nil
//        }
//        
//        if self.game.state == .revealFirstCard {
//            do { try self.game.revealFirstCard(fingerIndex: fingerIndex, cardValueIndex: cardValueIndex) }
//            catch { preconditionFailure("failure to reveal first card: \(error)") }
//        } else {
//            do { try self.game.revealSecondCard(fingerIndex: fingerIndex, cardValueIndex: cardValueIndex) }
//            catch { preconditionFailure("failure to reveal first card: \(error)") }
//        }
//        
//        // This class accounts for revealing the first and second card.
//        if self.game.state == .drawOrTakeDiscard {
//            scene.controller = DrawOrTakeDiscardSingleplayerController(game: self.game, rng: self.rng)
//        } else {
//            scene.controller = RevealCardSingleplayerController(game: self.game, rng: self.rng)
//        }
//    }
//    
//    func playAsModel(_ scene: SingleplayerScene) async {
//        let playerNode = scene.playerNodes[self.game.playerIndex]
//        if self.game.state == .revealFirstCard {
//            await self.revealCard(scene, fingerIndex: 0, cardNode: playerNode.cardNodes[0]!)
//        } else {
//            let move: Move;
//            do { move = try scene.models[self.game.playerIndex - 1].chooseMove(game: self.game) }
//            catch { preconditionFailure("failed to choose model move") }
//            guard case .revealSecondCard(let fingerIndex) = move else { preconditionFailure("invalid model move") }
//            await self.revealCard(scene, fingerIndex: fingerIndex, cardNode: playerNode.cardNodes[fingerIndex]!)
//        }
//    }
//}
//
//class DrawOrTakeDiscardSingleplayerController: SingleplayerController {
//    enum Touching {
//        case discard
//        case draw
//    }
//    
//    var touching: Touching? = nil
//    
//    override func didEnter(_ scene: SingleplayerScene) {
//        scene.drawPileNode.effect = .highlight
//        scene.discardNode!.effect = .highlight
//        if self.game.playerIndex > 0 {
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.playAsModel(scene)
//            }
//        }
//    }
//    
//    override func didExit(_ scene: SingleplayerScene) {
//        scene.drawPileNode.effect = nil
//        scene.discardNode!.effect = nil
//        self.score(scene)
//    }
//    
//    override func touchesBegan(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {
//        guard scene.activeTask == nil else { return }
//        
//        if let _ = touches.first(where: scene.discardNode!.contains) {
//            self.touching = .discard
//            scene.drawPileNode.effect = nil
//            scene.discardNode!.effect = nil
//            scene.discardNode!.zPosition = 5
//            for cardNode in scene.playerNodes[self.game.playerIndex].cardNodes {
//                guard let cardNode = cardNode else { continue }
//                cardNode.effect = .highlight
//            }
//        } else if let _ = touches.first(where: scene.drawPileNode.contains) {
//            self.touching = .draw
//            let drawNode = scene.createDraw()
//            scene.drawNode = drawNode
//            scene.drawNode!.zPosition = 5
//            scene.drawPileNode.effect = nil
//            scene.discardNode!.effect = nil
//            // TODO: highlight draw node landing?
//        }
//    }
//    
//    override func touchesMoved(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {
//        if self.touching == .discard, let touch = touches.first {
//            scene.discardNode!.position = touch.location(in: scene)
//        } else if self.touching == .draw, let touch = touches.first {
//            scene.drawNode!.position = touch.location(in: scene)
//        }
//    }
//    
//    override func touchesEnded(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {
//        guard scene.activeTask == nil else { return }
//        defer { self.touching = nil }
//
//        if self.touching == .discard {
//            let playerNode = scene.playerNodes[self.game.playerIndex]
//            if let (fingerIndex, cardNode, touch) = playerNode.getFirstCard(touchedBy: touches) {
//                scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//                scene.activeTask = Task {
//                    defer { scene.activeTask = nil }
//                    await self.replaceWithDiscard(scene, playerNode: playerNode, fingerIndex: fingerIndex, cardNode: cardNode)
//                }
//            } else {
//                scene.activeTask = Task {
//                    defer { scene.activeTask = nil }
//                    await scene.discardNode!.run(SKAction.group([
//                        SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//                        SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                    ]))
//                    scene.drawPileNode.effect = .highlight
//                    scene.discardNode!.effect = .highlight
//                    scene.discardNode!.zPosition = 1
//                }
//            }
//            for cardNode in scene.playerNodes[self.game.playerIndex].cardNodes {
//                guard let cardNode = cardNode else { continue }
//                cardNode.effect = nil
//            }
//        } else if self.touching == .draw {
//            if let touch = touches.first(where: scene.drawOutlineNode.contains) {
//                scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//                scene.activeTask = Task {
//                    defer { scene.activeTask = nil }
//                    await self.drawCard(scene)
//                }
//            } else {
//                scene.activeTask = Task {
//                    defer { scene.activeTask = nil }
//                    await scene.drawNode!.run(SKAction.group([
//                        SKAction.move(to: scene.computeDrawPilePosition(), duration: 0.1),
//                        SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                    ]))
//                    scene.drawNode!.removeFromParent()
//                    scene.drawNode = nil
//                    scene.drawPileNode.effect = .highlight
//                    scene.discardNode!.effect = .highlight
//                }
//            }
//            // TODO: unhighlight draw
//        } else if let touch = touches.first(where: scene.menuNode.contains) {
//            scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.shuffle(scene)
//            }
//        }
//    }
//    
//    func drawCard(_ scene: SingleplayerScene) async {
//        let cardValueIndex = Int.randomIndex(weights: self.game.drawPile)
//        
//        await scene.drawNode!.run(SKAction.group([
//            scene.drawNode!.flipAction(cardValue: self.game.rules.cardValues[cardValueIndex]),
//            SKAction.move(to: scene.computeDrawPosition(), duration: 0.1),
//        ]))
//        scene.drawNode!.zPosition = 1
//        
//        do { try self.game.drawCard(cardValueIndex: cardValueIndex) }
//        catch { preconditionFailure("failed to draw: \(error)") }
//        
//        scene.controller = ReplaceWithDrawSingleplayerController(game: self.game, rng: self.rng)
//    }
//    
//    func replaceWithDiscard(_ scene: SingleplayerScene, playerNode: PlayerNode, fingerIndex: Int, cardNode: CardNode) async {
//        let replacedCardValueIndex = cardNode.cardValue == nil ? Int.randomIndex(weights: self.game.hiddenPile) : 0
//
//        let discardNode = scene.discardNode!
//        playerNode.cardNodes[fingerIndex] = discardNode
//        scene.discardNode = cardNode
//        discardNode.move(toParent: playerNode)
//        cardNode.move(toParent: scene)
//    
//        async let drawAction = discardNode.run(
//            SKAction.move(to: playerNode.computeCardPosition(forIndex: fingerIndex), duration: 0.2)
//        )
//        async let cardAction = cardNode.run(SKAction.group([
//            cardNode.flipAction(cardValue: cardNode.cardValue ?? self.game.rules.cardValues[replacedCardValueIndex]),
//            SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//            SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//        ]))
//
//        let _ = await (drawAction, cardAction)
//        
//        let playerIndex = self.game.playerIndex
//        do { try self.game.takeDiscard() }
//        catch { preconditionFailure("failed to take discard: \(error)") }
//        do { try self.game.replaceWithDiscard(fingerIndex: fingerIndex, replacedCardValueIndex: replacedCardValueIndex) }
//        catch { preconditionFailure("failed to replace with discard: \(error)") }
//        
//        if self.game.players[playerIndex].hand.fingers[fingerIndex].isCleared {
//            let columnStart = fingerIndex / self.game.rules.handRowCount * self.game.rules.handRowCount
//            
//            // TODO: simultaneous
//            for fingerIndex in columnStart..<columnStart + self.game.rules.handRowCount {
//                let cardNode = playerNode.cardNodes[fingerIndex]!
//                playerNode.cardNodes[fingerIndex] = nil
//                cardNode.zPosition = 5
//                cardNode.move(toParent: scene)
//                await cardNode.run(
//                    SKAction.group([
//                        SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//                        SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                    ])
//                )
//                scene.discardNode!.removeFromParent()
//                scene.discardNode = cardNode
//                cardNode.zPosition = 1
//            }
//        }
//
//        if self.game.state == .revealHiddenCards || self.game.state == .scoreAndDealNextRound {
//            scene.controller = RevealHiddenCardsAndScoreController(game: self.game, rng: self.rng)
//        } else {
//            scene.controller = DrawOrTakeDiscardSingleplayerController(game: self.game, rng: self.rng)
//        }
//    }
//    
//    func playAsModel(_ scene: SingleplayerScene) async {
//        let playerNode = scene.playerNodes[self.game.playerIndex]
//        
//        let move: Move;
//        do { move = try scene.models[self.game.playerIndex - 1].chooseMove(game: self.game) }
//        catch { preconditionFailure("failed to choose model move") }
//        if case .drawCard = move {
//            scene.drawNode = scene.createDraw()
//            await self.drawCard(scene)
//        } else if case .takeDiscard = move {
//            var copyWithDiscard = self.game
//            do { try copyWithDiscard.takeDiscard() }
//            catch { preconditionFailure("failed to take discard: \(error)") }
//            
//            let move: Move;
//            do { move = try scene.models[self.game.playerIndex - 1].chooseMove(game: copyWithDiscard) }
//            catch { preconditionFailure("failed to choose model move") }
//            
//            if case .replaceWithDiscard(let fingerIndex) = move {
//                await self.replaceWithDiscard(scene, playerNode: playerNode, fingerIndex: fingerIndex, cardNode: playerNode.cardNodes[fingerIndex]!)
//            } else {
//                preconditionFailure("invalid model move")
//            }
//        } else {
//            preconditionFailure("invalid model move")
//        }
//    }
//}
//
//class ReplaceWithDrawSingleplayerController: SingleplayerController {
//    enum Touching {
//        case draw
//    }
//    
//    var touching: Touching? = nil
//    
//    override func didEnter(_ scene: SingleplayerScene) {
//        scene.drawNode!.effect = .highlight
//        if self.game.playerIndex > 0 {
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.playAsModel(scene)
//            }
//        }
//    }
//    
//    override func didExit(_ scene: SingleplayerScene) {
//        scene.drawNode?.effect = nil
//        self.score(scene)
//    }
//    
//    override func touchesBegan(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {
//        guard scene.activeTask == nil else { return }
//        
//        if let _ = touches.first(where: scene.drawNode!.contains) {
//            self.touching = .draw
//            scene.discardNode!.effect = .highlight
//            scene.drawNode!.effect = nil
//            scene.drawNode!.zPosition = 5
//            for cardNode in scene.playerNodes[self.game.playerIndex].cardNodes {
//                guard let cardNode = cardNode else { continue }
//                cardNode.effect = .highlight
//            }
//        }
//    }
//    
//    override func touchesMoved(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {
//        if self.touching == .draw, let touch = touches.first {
//            scene.drawNode!.position = touch.location(in: scene)
//        }
//    }
//    
//    override func touchesEnded(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {
//        guard scene.activeTask == nil else { return }
//        defer { self.touching = nil }
//        
//        let playerNode = scene.playerNodes[self.game.playerIndex]
//        if self.touching == .draw {
//            scene.discardNode!.effect = nil
//            for cardNode in scene.playerNodes[self.game.playerIndex].cardNodes {
//                guard let cardNode = cardNode else { continue }
//                cardNode.effect = nil
//            }
//            
//            if let (fingerIndex, cardNode, touch) = playerNode.getFirstCard(touchedBy: touches) {
//                scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//                scene.activeTask = Task {
//                    defer { scene.activeTask = nil }
//                    await self.replaceWithDraw(scene, playerNode: playerNode, fingerIndex: fingerIndex, cardNode: cardNode)
//                }
//            } else if let touch = touches.first(where: scene.discardPileOutlineNode.contains) {
//                scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//                scene.activeTask = Task {
//                    defer { scene.activeTask = nil }
//                    await self.discardDraw(scene)
//                }
//            } else {
//                scene.activeTask = Task {
//                    defer { scene.activeTask = nil }
//                    await scene.drawNode!.run(SKAction.group([
//                        SKAction.move(to: scene.computeDrawPosition(), duration: 0.1),
//                        SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                    ]))
//                    scene.drawNode!.effect = .highlight
//                }
//            }
//            // TODO: unhighlight draw
//        } else if let touch = touches.first(where: scene.menuNode.contains) {
//            scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.shuffle(scene)
//            }
//        }
//    }
//    
//    func replaceWithDraw(_ scene: SingleplayerScene, playerNode: PlayerNode, fingerIndex: Int, cardNode: CardNode) async {
//        let replacedCardValueIndex = cardNode.cardValue == nil ? Int.randomIndex(weights: self.game.hiddenPile) : 0
//
//        let drawNode = scene.drawNode!
//        let discardNode = scene.discardNode
//        playerNode.cardNodes[fingerIndex] = drawNode
//        scene.discardNode = cardNode
//        drawNode.move(toParent: playerNode)
//        cardNode.move(toParent: scene)
//        cardNode.zPosition = 5
//    
//        async let drawAction = drawNode.run(
//            SKAction.move(to: playerNode.computeCardPosition(forIndex: fingerIndex), duration: 0.2)
//        )
//        async let cardAction = cardNode.run(SKAction.group([
//            cardNode.flipAction(cardValue: cardNode.cardValue ?? self.game.rules.cardValues[replacedCardValueIndex]),
//            SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//            SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//        ]))
//
//        let _ = await (drawAction, cardAction)
//        scene.drawNode = nil
//        cardNode.zPosition = 1
//        discardNode?.removeFromParent()
//        
//        let playerIndex = self.game.playerIndex
//        do { try self.game.replaceWithDraw(fingerIndex: fingerIndex, replacedCardValueIndex: replacedCardValueIndex) }
//        catch { preconditionFailure("failed to replace with discard: \(error)") }
//
//        if self.game.players[playerIndex].hand.fingers[fingerIndex].isCleared {
//            let columnStart = fingerIndex / self.game.rules.handRowCount * self.game.rules.handRowCount
//            
//            // TODO: simultaneous
//            for fingerIndex in columnStart..<columnStart + self.game.rules.handRowCount {
//                let cardNode = playerNode.cardNodes[fingerIndex]!
//                playerNode.cardNodes[fingerIndex] = nil
//                cardNode.zPosition = 5
//                cardNode.move(toParent: scene)
//                await cardNode.run(
//                    SKAction.group([
//                        SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//                        SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                    ])
//                )
//                scene.discardNode!.removeFromParent()
//                scene.discardNode = cardNode
//                cardNode.zPosition = 1
//            }
//        }
//        
//        if self.game.state == .revealHiddenCards || self.game.state == .scoreAndDealNextRound {
//            scene.controller = RevealHiddenCardsAndScoreController(game: self.game, rng: self.rng)
//        } else {
//            scene.controller = DrawOrTakeDiscardSingleplayerController(game: self.game, rng: self.rng)
//        }
//    }
//    
//    func discardDraw(_ scene: SingleplayerScene) async {
//        await scene.drawNode!.run(SKAction.group([
//            SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//            SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//        ]))
//        scene.discardNode!.removeFromParent()
//        scene.discardNode = scene.drawNode
//        scene.drawNode = nil
//
//        scene.controller = RevealHiddenSingleplayerController(game: self.game, rng: self.rng)
//    }
//    
//    func discardDrawAndReveal(_ scene: SingleplayerScene, playerNode: PlayerNode, fingerIndex: Int, cardNode: CardNode) async {
//        await scene.drawNode!.run(SKAction.group([
//            SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//            SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//        ]))
//        scene.discardNode!.removeFromParent()
//        scene.discardNode = scene.drawNode
//        scene.drawNode = nil
//        
//        let replacedCardValueIndex = cardNode.cardValue == nil ? Int.randomIndex(weights: self.game.hiddenPile) : 0
//        
//        await cardNode.flip(cardValue: self.game.rules.cardValues[replacedCardValueIndex])
//        for cardNode in playerNode.cardNodes {
//            guard let cardNode = cardNode else { continue }
//            cardNode.effect = nil
//        }
//        
//        let playerIndex = self.game.playerIndex
//        do { try self.game.discardDrawAndReveal(fingerIndex: fingerIndex, replacedCardValueIndex: replacedCardValueIndex) }
//        catch { preconditionFailure("failed to replace with discard: \(error)") }
//        
//        if self.game.players[playerIndex].hand.fingers[fingerIndex].isCleared {
//            let columnStart = fingerIndex / self.game.rules.handRowCount * self.game.rules.handRowCount
//            
//            // TODO: simultaneous
//            for fingerIndex in columnStart..<columnStart + self.game.rules.handRowCount {
//                let cardNode = playerNode.cardNodes[fingerIndex]!
//                playerNode.cardNodes[fingerIndex] = nil
//                cardNode.zPosition = 5
//                cardNode.move(toParent: scene)
//                await cardNode.run(
//                    SKAction.group([
//                        SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//                        SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                    ])
//                )
//                scene.discardNode!.removeFromParent()
//                scene.discardNode = cardNode
//                cardNode.zPosition = 1
//            }
//        }
//        
//        if self.game.state == .revealHiddenCards || self.game.state == .scoreAndDealNextRound {
//            scene.controller = RevealHiddenCardsAndScoreController(game: self.game, rng: self.rng)
//        } else {
//            scene.controller = DrawOrTakeDiscardSingleplayerController(game: self.game, rng: self.rng)
//        }
//    }
//    
//    func playAsModel(_ scene: SingleplayerScene) async {
//        let playerNode = scene.playerNodes[self.game.playerIndex]
//        
//        let move: Move;
//        do { move = try scene.models[self.game.playerIndex - 1].chooseMove(game: self.game) }
//        catch { preconditionFailure("failed to choose model move") }
//        if case .replaceWithDraw(let fingerIndex) = move {
//            await self.replaceWithDraw(scene, playerNode: playerNode, fingerIndex: fingerIndex, cardNode: playerNode.cardNodes[fingerIndex]!)
//        } else if case .discardDrawAndReveal(let fingerIndex) = move {
//            await self.discardDrawAndReveal(scene, playerNode: playerNode, fingerIndex: fingerIndex, cardNode: playerNode.cardNodes[fingerIndex]!)
//        }
//    }
//}
//
//class RevealHiddenSingleplayerController: SingleplayerController {
//    override func didEnter(_ scene: SingleplayerScene) {
//        for cardNode in scene.playerNodes[self.game.playerIndex].cardNodes {
//            guard let cardNode = cardNode else { continue }
//            if cardNode.cardValue == nil {
//                cardNode.effect = .highlight
//            } else {
//                cardNode.effect = .fade
//            }
//        }
//        
//        if self.game.playerIndex > 0 {
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.playAsModel(scene)
//            }
//        }
//    }
//    
//    override func didExit(_ scene: SingleplayerScene) {
//        self.score(scene)
//    }
//    
//    override func touchesEnded(_ scene: SingleplayerScene, _ touches: Set<UITouch>, with event: UIEvent?) {
//        guard scene.activeTask == nil else { return }
//        
//        let playerNode = scene.playerNodes[self.game.playerIndex]
//        if let (fingerIndex, cardNode, touch) = playerNode.getFirstCard(touchedBy: touches) {
//            if cardNode.cardValue == nil {
//                scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//                scene.activeTask = Task {
//                    defer { scene.activeTask = nil }
//                    await self.revealHidden(scene, playerNode: playerNode, fingerIndex: fingerIndex, cardNode: cardNode)
//                }
//            }
//        } else if let touch = touches.first(where: scene.menuNode.contains) {
//            scene.impactFeedbackGenerator.impactOccurred(intensity: 0.5, at: touch.location(in: scene))
//            scene.activeTask = Task {
//                defer { scene.activeTask = nil }
//                await self.shuffle(scene)
//            }
//        }
//    }
//    
//    func revealHidden(_ scene: SingleplayerScene, playerNode: PlayerNode, fingerIndex: Int, cardNode: CardNode) async {
//        let replacedCardValueIndex = cardNode.cardValue == nil ? Int.randomIndex(weights: self.game.hiddenPile) : 0
//        
//        await cardNode.flip(cardValue: self.game.rules.cardValues[replacedCardValueIndex])
//        for cardNode in playerNode.cardNodes {
//            guard let cardNode = cardNode else { continue }
//            cardNode.effect = nil
//        }
//        
//        let playerIndex = self.game.playerIndex
//        do { try self.game.discardDrawAndReveal(fingerIndex: fingerIndex, replacedCardValueIndex: replacedCardValueIndex) }
//        catch { preconditionFailure("failed to replace with discard: \(error)") }
//        
//        if self.game.players[playerIndex].hand.fingers[fingerIndex].isCleared {
//            let columnStart = fingerIndex / self.game.rules.handRowCount * self.game.rules.handRowCount
//            
//            // TODO: simultaneous
//            for fingerIndex in columnStart..<columnStart + self.game.rules.handRowCount {
//                let cardNode = playerNode.cardNodes[fingerIndex]!
//                playerNode.cardNodes[fingerIndex] = nil
//                cardNode.move(toParent: scene)
//                cardNode.zPosition = 5
//                await cardNode.run(
//                    SKAction.group([
//                        SKAction.move(to: scene.computeDiscardPosition(), duration: 0.1),
//                        SKAction.playSoundFileNamed("Set Down", waitForCompletion: false)
//                    ])
//                )
//                scene.discardNode!.removeFromParent()
//                scene.discardNode = cardNode
//                cardNode.zPosition = 1
//            }
//        }
//        
//        if self.game.state == .revealHiddenCards || self.game.state == .scoreAndDealNextRound {
//            scene.controller = RevealHiddenCardsAndScoreController(game: self.game, rng: self.rng)
//        } else {
//            scene.controller = DrawOrTakeDiscardSingleplayerController(game: self.game, rng: self.rng)
//        }
//    }
//    
//    func playAsModel(_ scene: SingleplayerScene) async {
//        let playerNode = scene.playerNodes[self.game.playerIndex]
//        
//        let move: Move;
//        do { move = try scene.models[self.game.playerIndex - 1].chooseMove(game: self.game) }
//        catch { preconditionFailure("failed to choose model move") }
//        if case .discardDrawAndReveal(let fingerIndex) = move {
//            await self.revealHidden(scene, playerNode: playerNode, fingerIndex: fingerIndex, cardNode: playerNode.cardNodes[fingerIndex]!)
//        } else {
//            preconditionFailure("invalid model move \(move)")
//        }
//    }
//}
//
//class RevealHiddenCardsAndScoreController: SingleplayerController {
//    override func didEnter(_ scene: SingleplayerScene) {
//        scene.activeTask = Task {
//            defer { scene.activeTask = nil }
//            for playerIndex in 0..<self.game.playerCount {
//                let playerNode = scene.playerNodes[playerIndex]
//                for fingerIndex in 0..<self.game.rules.handFingerCount {
//                    guard let cardNode = playerNode.cardNodes[fingerIndex] else { continue }
//                    if self.game.players[playerIndex].hand[fingerIndex].isHidden {
//                        let revealedCardValueIndex = self.game.pickRandomHidden(using: &self.rng)
//                        do { try self.game.revealHiddenCard(fingerIndex: fingerIndex, revealedCardValueIndex: revealedCardValueIndex) }
//                        catch { preconditionFailure("failed to reveal hidden card \(error)") }
//                        await cardNode.flip(cardValue: self.game.rules.cardValues[revealedCardValueIndex])
//                    }
//                }
//            }
//            
//            do { try self.game.scoreAndDealNextRound() }
//            catch { preconditionFailure("failed to reveal hidden card \(error)") }
//            
//            self.score(scene)
//            scene.controller = StartSingleplayerController(game: self.game, rng: self.rng)
//        }
//    }
//}
