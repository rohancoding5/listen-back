import AVFoundation
import Foundation
import SoundAnalysis

final class Listener: NSObject, SNResultsObserving {
  var windows: [[String: Any]] = []

  func request(_ request: SNRequest, didProduce result: SNResult) {
    guard let result = result as? SNClassificationResult else { return }
    var names: [String: Double] = [:]
    for one in result.classifications where one.confidence >= 0.05 {
      names[one.identifier] = (one.confidence * 1000).rounded() / 1000
    }
    windows.append([
      "start": result.timeRange.start.seconds,
      "end": result.timeRange.end.seconds,
      "names": names,
    ])
  }
}

@main
struct Sounds {
  static func main() throws {
    let length = Double(CommandLine.arguments[1])!
    for file in CommandLine.arguments.dropFirst(2) {
      let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
      request.windowDuration = CMTime(seconds: length, preferredTimescale: 48000)
      request.overlapFactor = 0.75
      let listener = Listener()
      let analyzer = try SNAudioFileAnalyzer(url: URL(fileURLWithPath: file))
      try analyzer.add(request, withObserver: listener)
      analyzer.analyze()
      let data = try JSONSerialization.data(withJSONObject: listener.windows)
      print(String(data: data, encoding: .utf8)!)
    }
  }
}
