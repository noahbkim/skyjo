import SpriteKit
import SwiftUI

struct CardView: View {
    var value: Int? = nil
    var font: Font = .system(size: 20)
    var foregroundColor: Color = .white
    var backgroundColor: Color = .init(red: 0.75, green: 0.75, blue: 0.75)
    var borderColor: Color = .white
    var borderWidth: CGFloat = 2.0
    var cornerRadius: CGFloat = 5.0
    var size: CGSize

    var body: some View {
        return Text("\(self.value == nil ? "" : String(self.value!))")
            .padding()
            .font(self.font)
            .frame(width: self.size.width, height: self.size.height)
            .foregroundStyle(self.foregroundColor)
            .background(self.backgroundColor)
            .clipShape(RoundedRectangle(cornerRadius: self.cornerRadius))
            .overlay {
                RoundedRectangle(cornerRadius: self.cornerRadius)
                    .strokeBorder(self.borderColor, lineWidth: self.borderWidth)
            }
    }
}

class Theme: Equatable {
    static func == (lhs: Theme, rhs: Theme) -> Bool {
        return type(of: lhs) == type(of: rhs)
    }
    
    func styleScene(scene: SKScene) {
        scene.backgroundColor = UIColor(Color(hex: 0x356546))
    }
    
    func stylePlayer(playerNode: PlayerNode) {}
    
    func getCardTexture(value: Int?, size: CGSize, scale: CGFloat) -> SKTexture {
        guard !size.isZero else { return SKTexture() }
        var view = CardView(size: size)
        if let value = value {
            view.value = value
            view.backgroundColor = self.getRevealedCardBackgroundColor(value: value)
        }
        let renderer = ImageRenderer(content: view)
        renderer.scale = scale
        return SKTexture(image: renderer.uiImage!)
    }
    
    func getRevealedCardBackgroundColor(value: Int) -> Color {
        switch value {
        case ..<0: return Color(hex: 0x0077BB)
        case 0: return Color(hex: 0x33BBEE)
        case 1...4: return Color(hex: 0x228833)
        case 5...8: return Color(hex: 0xDDAA33)
        default: return Color(hex: 0xCC3311)
        }
    }
}
