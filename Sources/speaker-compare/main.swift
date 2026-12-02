import CoreML
import Foundation
import WeSpeakerCoreML

// swift run speaker-compare a.m4a b.wav [--model WeSpeakerResNet293LM.mlpackage]
var args = Array(CommandLine.arguments.dropFirst())
var modelPath: String?
if let i = args.firstIndex(of: "--model"), i + 1 < args.count {
    modelPath = args[i + 1]
    args.removeSubrange(i...(i + 1))
}
guard args.count == 2 else {
    FileHandle.standardError.write("usage: speaker-compare a.wav b.wav [--model path/to/model.mlpackage]\n".data(using: .utf8)!)
    exit(2)
}

do {
    let model: WeSpeaker
    if let modelPath {
        model = try WeSpeaker(modelURL: URL(fileURLWithPath: modelPath))
    } else {
        model = try await WeSpeaker.load()
    }
    let a = try model.embedding(contentsOf: URL(fileURLWithPath: args[0]))
    let b = try model.embedding(contentsOf: URL(fileURLWithPath: args[1]))
    print(String(format: "similarity %.3f", WeSpeaker.similarity(a, b)))
} catch {
    FileHandle.standardError.write("error: \(error.localizedDescription)\n".data(using: .utf8)!)
    exit(1)
}
