import CoreML

import Skynet

enum Move {
    case revealSecondCard(Int)
    case drawCard
    case takeDiscard
    case replaceWithDraw(Int)
    case discardDrawAndReveal(Int)
    case replaceWithDiscard(Int)
}

class Model {
    private let model: MLModel

    init(name: String = "Max.20261229") throws {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            throw CocoaError(.fileNoSuchFile)
        }
        self.model = try MLModel(contentsOf: url)
    }

    func chooseMove(game: Game) throws -> Move {
        let spatialSize = skynet.encode_spatial(game.inner)
        assert(spatialSize == 408)
        var spatial = [Float](repeating: 0, count: spatialSize)
        skynet.encode_spatial(game.inner, &spatial)

        let nonspatialSize = skynet.encode_nonspatial(game.inner)
        assert(nonspatialSize == 69)
        var nonspatial = [Float](repeating: 0, count: nonspatialSize)
        skynet.encode_nonspatial(game.inner, &nonspatial)

        // The model's inputs and outputs are all Float16.
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "spatial": Self.feature(spatial, shape: [1, 2, 3, 4, 17]),
            "non_spatial": Self.feature(nonspatial, shape: [1, 69]),
        ])
        let output = try self.model.prediction(from: input)
        guard let logits = output.featureValue(for: "policy_logits")?.multiArrayValue else {
            throw CocoaError(.featureUnsupported)
        }
        
        let move = skynet.decode_move(game.inner, MLShapedArray<Float16>(logits).scalars.map { Float($0) })
        switch move.kind {
        case skynet.Move.Kind.REVEAL_SECOND_CARD:
            return Move.revealSecondCard(Int(move.finger_index))
        case skynet.Move.Kind.DRAW_CARD:
            return Move.drawCard
        case skynet.Move.Kind.TAKE_DISCARD:
            return Move.takeDiscard
        case skynet.Move.Kind.REPLACE_WITH_DRAW:
            return Move.replaceWithDraw(Int(move.finger_index))
        case skynet.Move.Kind.DISCARD_DRAW_AND_REVEAL:
            return Move.discardDrawAndReveal(Int(move.finger_index))
        case skynet.Move.Kind.REPLACE_WITH_DISCARD:
            return Move.replaceWithDiscard(Int(move.finger_index))
        default:
            preconditionFailure("unknown move kind")
        }
    }

    private static func feature(_ values: [Float], shape: [Int]) -> MLFeatureValue {
        let array = MLShapedArray<Float16>(scalars: values.map { Float16($0) }, shape: shape)
        return MLFeatureValue(multiArray: MLMultiArray(array))
    }
}

