import CoreML
import Foundation
import WeSpeakerCoreML

// swift run -c release speaker-bench ane clips/ [--model WeSpeakerResNet293LM.mlpackage]
// Times one compute unit per run. For clean numbers: idle Mac on power, one unit per process.
var args = Array(CommandLine.arguments.dropFirst())
var modelPath: String?
if let i = args.firstIndex(of: "--model"), i + 1 < args.count {
    modelPath = args[i + 1]
    args.removeSubrange(i...(i + 1))
}
let units: [String: MLComputeUnits] = ["ane": .cpuAndNeuralEngine, "gpu": .cpuAndGPU, "cpu": .cpuOnly, "all": .all]
guard args.count == 2, let computeUnits = units[args[0]] else {
    FileHandle.standardError.write("usage: speaker-bench ane|gpu|cpu|all <folder of audio files> [--model path]\n".data(using: .utf8)!)
    exit(2)
}
let audioExtensions: Set<String> = ["wav", "m4a", "mp3", "aiff", "aif", "caf", "flac"]
let files = try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: args[1]), includingPropertiesForKeys: nil)
    .filter { audioExtensions.contains($0.pathExtension.lowercased()) }.sorted { $0.path < $1.path }
guard !files.isEmpty else {
    FileHandle.standardError.write("no audio files in \(args[1])\n".data(using: .utf8)!)
    exit(2)
}

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

var modelURL: URL
if let modelPath { modelURL = URL(fileURLWithPath: modelPath) } else { modelURL = try await WeSpeaker.downloadModel() }
if modelURL.pathExtension == "mlpackage" { modelURL = try await MLModel.compileModel(at: modelURL) }
let config = MLModelConfiguration()
config.computeUnits = computeUnits

var t = now()
let model = try MLModel(contentsOf: modelURL, configuration: config)
let loadSeconds = now() - t

// Model time: one 3 s window, 5 warmup runs, median of 30.
let window = WeSpeaker.windows(try AudioLoader.samples(contentsOf: files[0]))[0]
t = now()
var feats = Fbank.compute(window)
for _ in 0..<99 { feats = Fbank.compute(window) }
let fbankMs = (now() - t) / 100 * 1000
let input = try MLMultiArray(shape: [1, NSNumber(value: Fbank.frameCount(window.count)), NSNumber(value: Fbank.numBins)],
                             dataType: .float32)
feats.withUnsafeBytes { input.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
let provider = try MLDictionaryFeatureProvider(dictionary: ["fbank": input])
for _ in 0..<5 { _ = try model.prediction(from: provider) }
var times = [Double]()
for _ in 0..<30 {
    t = now()
    _ = try model.prediction(from: provider)
    times.append((now() - t) * 1000)
}
times.sort()
let median = (times[14] + times[15]) / 2

// Where Core ML puts the work, by its estimated cost per op.
var placement = "unknown (needs macOS 14.4)"
if #available(macOS 14.4, iOS 17.4, *) {
    let plan = try await MLComputePlan.load(contentsOf: modelURL, configuration: config)
    if case .program(let program) = plan.modelStructure, let main = program.functions["main"] {
        var cost: [String: Double] = [:]
        for op in main.block.operations {
            let device: String
            switch plan.deviceUsage(for: op)?.preferred {
            case .some(.neuralEngine): device = "Neural Engine"
            case .some(.gpu): device = "GPU"
            case .some(.cpu): device = "CPU"
            default: continue
            }
            cost[device, default: 0] += plan.estimatedCost(of: op)?.weight ?? 0
        }
        let total = max(cost.values.reduce(0, +), 1e-9)
        placement = cost.filter { $0.value / total >= 0.001 }.sorted { $0.value > $1.value }
            .map { "\($0.key) \(String(format: "%.1f", $0.value / total * 100))%" }.joined(separator: ", ")
    }
}

// End to end: read every file, fbank, all windows, average.
let speaker = try WeSpeaker(modelURL: modelURL, computeUnits: computeUnits)
var audioSeconds = 0.0
t = now()
for url in files {
    let x = try AudioLoader.samples(contentsOf: url)
    audioSeconds += Double(x.count) / Double(WeSpeaker.sampleRate)
    _ = try speaker.embedding(of: x)
}
let endToEnd = audioSeconds / (now() - t)

print("""
compute units  \(args[0])
placement      \(placement)
load           \(String(format: "%.2f", loadSeconds)) s
model          \(String(format: "%.2f", median)) ms per 3 s window (median of 30, range \(String(format: "%.2f", times[0]))–\(String(format: "%.2f", times[29]))), \(Int(3000 / median))× real time
fbank          \(String(format: "%.2f", fbankMs)) ms per window
end to end     \(Int(endToEnd))× real time over \(files.count) files, \(Int(audioSeconds)) s of audio
""")
