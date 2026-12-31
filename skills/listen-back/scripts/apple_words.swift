import AVFoundation
import Foundation
import Speech

@main struct Words {
  static func main() async throws {
    let language = CommandLine.arguments[1]
    let install = CommandLine.arguments.contains("--install")
    let files = CommandLine.arguments.dropFirst(2).filter { $0 != "--install" }
    guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: language)) else {
      print("{\"error\": \"unsupported\"}")
      return
    }
    let ready = await SpeechTranscriber.installedLocales.map { $0.identifier(.bcp47) }
    if !ready.contains(locale.identifier(.bcp47)) {
      if !install {
        print("{\"error\": \"missing\"}")
        return
      }
      if let request = try await AssetInventory.assetInstallationRequest(supporting: [listener(locale)]) {
        try await request.downloadAndInstall()
      }
    }
    for file in files {
      let data = try JSONSerialization.data(withJSONObject: ["words": try await words(file, locale)])
      print(String(data: data, encoding: .utf8)!)
    }
  }

  static func listener(_ locale: Locale) -> SpeechTranscriber {
    SpeechTranscriber(
      locale: locale, transcriptionOptions: [], reportingOptions: [],
      attributeOptions: [.audioTimeRange, .transcriptionConfidence])
  }

  static func words(_ file: String, _ locale: Locale) async throws -> [[String: Any]] {
    let listener = listener(locale)
    let sound = try AVAudioFile(forReading: URL(fileURLWithPath: file))
    let analyzer = SpeechAnalyzer(modules: [listener])
    let reader = Task { () -> [[String: Any]] in
      var words: [[String: Any]] = []
      var last = 0.0
      for try await part in listener.results {
        for run in part.text.runs {
          let text = String(part.text[run.range].characters).trimmingCharacters(in: .whitespacesAndNewlines)
          if let time = run.audioTimeRange, !text.isEmpty {
            let start = time.start.seconds.isFinite ? time.start.seconds : last
            let end = time.end.seconds.isFinite ? time.end.seconds : start + 0.2
            let sure = run.transcriptionConfidence ?? 1
            words.append(["word": text, "start": start, "end": end, "sure": sure.isFinite ? sure : 0])
            last = end
          }
        }
      }
      return words
    }
    if let last = try await analyzer.analyzeSequence(from: sound) {
      try await analyzer.finalizeAndFinish(through: last)
    } else {
      await analyzer.cancelAndFinishNow()
    }
    return try await reader.value
  }
}
