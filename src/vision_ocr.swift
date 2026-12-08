import Foundation
import Vision
import AppKit

struct OCRLine {
    let text: String
    let minX: CGFloat
    let maxX: CGFloat
    let midX: CGFloat
    let topY: CGFloat // 0 = top of page, 1 = bottom of page
    let height: CGFloat
}

func recognizeImage(at path: String) -> String {
    guard let nsImage = NSImage(contentsOfFile: path),
          let tiff = nsImage.tiffRepresentation,
          let bitmap = NSBitmapImageRep(data: tiff),
          let cgImage = bitmap.cgImage else {
        return ""
    }

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.recognitionLanguages = ["en-US"]

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return ""
    }

    guard let results = request.results else { return "" }

    var lines: [OCRLine] = []
    for obs in results {
        guard let candidate = obs.topCandidates(1).first else { continue }
        let box = obs.boundingBox
        // Vision coordinates have origin at bottom-left; flip Y so 0 is top
        let topY = 1.0 - (box.origin.y + box.size.height)
        lines.append(OCRLine(
            text: candidate.string,
            minX: box.origin.x,
            maxX: box.origin.x + box.size.width,
            midX: box.origin.x + box.size.width / 2.0,
            topY: topY,
            height: box.size.height
        ))
    }

    // Detect 3-column table pages (e.g. Troubleshooting table / Torque table) -> row-by-row reading order
    let allTextUpper = lines.map { $0.text.uppercased() }.joined(separator: " ")
    let isTablePage = allTextUpper.contains("MOST LIKELY CAUSE") || allTextUpper.contains("WHAT TO DO / CHECK") || allTextUpper.contains("SCREW TORQUE REQUIREMENTS")

    // Detect two-column layout: many lines strictly on left (<0.52) and right (>0.48), few spanning center
    let bodyLines = lines.filter { $0.topY > 0.08 && $0.topY < 0.93 }
    let leftOnly = bodyLines.filter { $0.maxX < 0.53 }
    let rightOnly = bodyLines.filter { $0.minX > 0.47 }
    let spanning = bodyLines.filter { $0.minX < 0.42 && $0.maxX > 0.58 }
    let isTwoColumn = !isTablePage && leftOnly.count >= 6 && rightOnly.count >= 6 && spanning.count < max(4, bodyLines.count / 5)

    func sortReadingOrder(_ items: [OCRLine]) -> [String] {
        let sorted = items.sorted { a, b in
            if abs(a.topY - b.topY) < 0.012 {
                return a.minX < b.minX
            }
            return a.topY < b.topY
        }
        return sorted.map { $0.text }
    }

    if isTablePage {
        // Group lines into visual rows and join columns with " | "
        let sorted = lines.sorted { a, b in
            if abs(a.topY - b.topY) < 0.014 {
                return a.minX < b.minX
            }
            return a.topY < b.topY
        }
        var rows: [[OCRLine]] = []
        for item in sorted {
            if var last = rows.last, let first = last.first, abs(item.topY - first.topY) < 0.014 {
                last.append(item)
                rows[rows.count - 1] = last
            } else {
                rows.append([item])
            }
        }
        return rows.map { row in
            row.sorted { $0.minX < $1.minX }.map { $0.text }.joined(separator: " | ")
        }.joined(separator: "\n")
    } else if isTwoColumn {
        let header = lines.filter { $0.topY <= 0.08 }
        let footer = lines.filter { $0.topY >= 0.93 }
        let fullWidthTop = bodyLines.filter { $0.minX < 0.42 && $0.maxX > 0.58 && $0.topY < 0.25 }
        let fullWidthTopSet = Set(fullWidthTop.map { "\($0.topY)-\($0.minX)-\($0.text)" })
        let remaining = bodyLines.filter { !fullWidthTopSet.contains("\($0.topY)-\($0.minX)-\($0.text)") }
        let leftCol = remaining.filter { $0.midX < 0.50 }
        let rightCol = remaining.filter { $0.midX >= 0.50 }

        var parts: [String] = []
        parts.append(contentsOf: sortReadingOrder(header))
        parts.append(contentsOf: sortReadingOrder(fullWidthTop))
        parts.append(contentsOf: sortReadingOrder(leftCol))
        parts.append(contentsOf: sortReadingOrder(rightCol))
        parts.append(contentsOf: sortReadingOrder(footer))
        return parts.joined(separator: "\n")
    } else {
        return sortReadingOrder(lines).joined(separator: "\n")
    }
}

let args = Array(CommandLine.arguments.dropFirst())
var output: [String: String] = [:]
for path in args {
    output[path] = recognizeImage(at: path)
}

if let data = try? JSONSerialization.data(withJSONObject: output, options: [.prettyPrinted]),
   let str = String(data: data, encoding: .utf8) {
    print(str)
}
