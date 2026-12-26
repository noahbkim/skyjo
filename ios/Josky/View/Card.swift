import SwiftUI
import SpriteKit

//struct HiddenCardView: View {
//    let size: CGSize
//    let theme: Theme
//    
//    var body: some View {
//        Rectangle()
//            .frame(width: self.size.width, height: self.size.height)
//            .background(Color.gray)
//            .clipShape(RoundedRectangle(cornerRadius: 10))
//    }
//}
//
//struct RevealedCardView: View {
//    let card_index: Int
//    let card_value: Int
//    let size: CGSize
//    let theme: Theme
//    
//    var foregroundColor: Color { self.theme.cardForegroundColors[self.card_index] }
//    var backgroundColor: Color { self.theme.cardBackgroundColors[self.card_index] }
//    var borderColor: Color { self.theme.cardBorderColors[self.card_index] }
//    
//    var body: some View {
//        return Text("\(self.card_value)")
//            .padding()
//            .font(.system(size: 25))
//            .frame(width: self.size.width, height: self.size.height)
//            .foregroundStyle(self.foregroundColor)
//            .background(self.backgroundColor)
//            .clipShape(RoundedRectangle(cornerRadius: 10))
//            .overlay {
//                RoundedRectangle(cornerRadius: 10)
//                    .strokeBorder(self.borderColor, lineWidth: 2)
//            }
//    }
//}

//struct FingerView: View {
//    let finger: Finger
//    let size: CGSize
//    let theme: Theme
//
//    var body: some View {
//        Group {
//            switch self.finger {
//            case .Hidden: HiddenCardView(size: self.size, theme: self.theme)
//            case .Revealed(let card_index): RevealedCardView(card_index: card_index, size: self.size, theme: self.theme)
//            case .Cleared: Rectangle()
//            }
//        }
//    }
//}
//
//@MainActor
//func spawn(_ finger: Finger, theme: Theme, size: CGSize, scale: CGFloat) -> SKSpriteNode? {
//    if finger.is_cleared {
//        return nil
//    }
//        
//    let renderer = ImageRenderer(content: FingerView(finger: finger, size: size, theme: theme))
//    renderer.scale = scale
//    guard let image = renderer.uiImage else { return nil }
//    return SKSpriteNode(texture: SKTexture(image: image), size: size)
//}
