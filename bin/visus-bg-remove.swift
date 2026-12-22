import CoreImage
import Foundation
import Vision

guard CommandLine.arguments.count >= 3 else {
    fputs("Usage: visus-bg-remove <input> <output.png>\n", stderr)
    exit(2)
}

let inURL = URL(fileURLWithPath: CommandLine.arguments[1])
let outURL = URL(fileURLWithPath: CommandLine.arguments[2])

guard let inputImage = CIImage(contentsOf: inURL) else {
    fputs("Failed to load input image\n", stderr)
    exit(1)
}

let handler = VNImageRequestHandler(ciImage: inputImage, options: [:])
let request = VNGenerateForegroundInstanceMaskRequest()

do {
    try handler.perform([request])
    guard let result = request.results?.first else {
        fputs("No foreground mask detected\n", stderr)
        exit(1)
    }
    let maskBuffer = try result.generateScaledMaskForImage(
        forInstances: result.allInstances,
        from: handler
    )
    let maskImage = CIImage(cvPixelBuffer: maskBuffer)
    let clearBg = CIImage(color: CIColor.clear).cropped(to: inputImage.extent)
    guard let filter = CIFilter(name: "CIBlendWithMask") else {
        fputs("CIBlendWithMask unavailable\n", stderr)
        exit(1)
    }
    filter.setValue(inputImage, forKey: kCIInputImageKey)
    filter.setValue(clearBg, forKey: kCIInputBackgroundImageKey)
    filter.setValue(maskImage, forKey: kCIInputMaskImageKey)
    guard let output = filter.outputImage else {
        fputs("Mask blend failed\n", stderr)
        exit(1)
    }
    let ctx = CIContext()
    let cs = CGColorSpaceCreateDeviceRGB()
    try ctx.writePNGRepresentation(of: output, to: outURL, format: .RGBA8, colorSpace: cs)
} catch {
    fputs("Vision error: \(error)\n", stderr)
    exit(1)
}
