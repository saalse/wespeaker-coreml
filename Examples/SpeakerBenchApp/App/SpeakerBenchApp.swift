import AVFoundation
import CoreML
import SwiftUI
import UIKit
import WeSpeakerCoreML

// Speed of WeSpeaker ResNet293-LM on this iPhone: the iOS twin of `speaker-bench`.
// Tap Run, or launch with arguments `<ane|gpu|cpu|all> <round>` (Scripts/bench-iphone.sh does that):
// it then runs once, prints a "BENCH {json}" line and appends it to Documents/bench.jsonl.

@main
struct SpeakerBenchApp: App {
    var body: some Scene {
        WindowGroup { BenchView() }
    }
}

struct BenchView: View {
    @State private var unit = "ane"
    @State private var status = "Pick compute units and tap Run.\nFirst run downloads the model (55 MB)."
    @State private var running = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Picker("Compute units", selection: $unit) {
                ForEach(["ane", "gpu", "cpu", "all"], id: \.self) { Text($0) }
            }
            .pickerStyle(.segmented)
            Button(running ? "Running…" : "Run") { Task { await run(unit: unit, round: "app") } }
                .buttonStyle(.borderedProminent)
                .disabled(running)
            Text(status).font(.system(.footnote, design: .monospaced)).textSelection(.enabled)
            Spacer()
        }
        .padding()
        .task {
            UIApplication.shared.isIdleTimerDisabled = true
            let args = CommandLine.arguments.dropFirst().filter { !$0.hasPrefix("-") }
            if let first = args.first, ["ane", "gpu", "cpu", "all"].contains(first) {
                unit = first
                await run(unit: first, round: args.dropFirst().first ?? "1")
            }
        }
    }

    func run(unit: String, round: String) async {
        running = true
        status = "running \(unit)…"
        let result: String
        do {
            result = try await Task.detached(priority: .userInitiated) { try await benchmark(unit: unit, round: round) }.value
        } catch {
            result = "{\"unit\":\"\(unit)\",\"round\":\"\(round)\",\"error\":\"\(error.localizedDescription)\"}"
        }
        print("BENCH " + result)
        fflush(stdout)
        append(result)
        status = pretty(result)
        running = false
    }
}

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

func benchmark(unit unitName: String, round: String) async throws -> String {
    let units: [String: MLComputeUnits] = ["ane": .cpuAndNeuralEngine, "gpu": .cpuAndGPU, "cpu": .cpuOnly, "all": .all]
    let computeUnits = units[unitName]!
    let modelURL = try await WeSpeaker.downloadModel()
    let clips = try testClips()
    let thermalBefore = thermalState()

    let config = MLModelConfiguration()
    config.computeUnits = computeUnits
    var t = now()
    let model = try MLModel(contentsOf: modelURL, configuration: config)
    let loadSeconds = now() - t

    // Model time: one 3 s window, first call, 5 warmup runs, median of 30.
    let window = WeSpeaker.windows(try AudioLoader.samples(contentsOf: clips[0]))[0]
    t = now()
    var feats = Fbank.compute(window)
    for _ in 0..<99 { feats = Fbank.compute(window) }
    let fbankMs = (now() - t) / 100 * 1000
    let input = try MLMultiArray(shape: [1, NSNumber(value: Fbank.frameCount(window.count)), NSNumber(value: Fbank.numBins)],
                                 dataType: .float32)
    feats.withUnsafeBytes { input.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    let provider = try MLDictionaryFeatureProvider(dictionary: ["fbank": input])
    let (firstCall, times) = try timePredictions(model, provider)
    let median = (times[14] + times[15]) / 2

    let placement = await placementShare(modelURL: modelURL, config: config)

    // End to end: read every clip, fbank, all windows, average.
    let speaker = try WeSpeaker(modelURL: modelURL, computeUnits: computeUnits)
    var audioSeconds = 0.0
    t = now()
    for url in clips {
        let x = try AudioLoader.samples(contentsOf: url)
        audioSeconds += Double(x.count) / Double(WeSpeaker.sampleRate)
        _ = try speaker.embedding(of: x)
    }
    let endToEnd = audioSeconds / (now() - t)

    let fields: [String: Any] = [
        "round": round, "unit": unitName, "machine": machine(), "ios": UIDevice.current.systemVersion,
        "thermal_before": thermalBefore, "thermal_after": thermalState(),
        "low_power": ProcessInfo.processInfo.isLowPowerModeEnabled,
        "load_s": rounded(loadSeconds, 2), "first_call_s": rounded(firstCall, 3),
        "median_ms": rounded(median, 2), "min_ms": rounded(times[0], 2), "max_ms": rounded(times[29], 2),
        "x_realtime": Int(3000 / median), "fbank_ms": rounded(fbankMs, 3), "e2e_x_realtime": Int(endToEnd),
        "placement": placement,
    ]
    let data = try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])
    return String(decoding: data, as: UTF8.self)
}

// Synchronous predictions, as in speaker-bench.
func timePredictions(_ model: MLModel, _ provider: MLFeatureProvider) throws -> (Double, [Double]) {
    var t = now()
    _ = try model.prediction(from: provider)
    let firstCall = now() - t
    for _ in 0..<5 { _ = try model.prediction(from: provider) }
    var times = [Double]()
    for _ in 0..<30 {
        t = now()
        _ = try model.prediction(from: provider)
        times.append((now() - t) * 1000)
    }
    return (firstCall, times.sorted())
}

/// Where Core ML puts the work, by its estimated cost per op.
func placementShare(modelURL: URL, config: MLModelConfiguration) async -> String {
    guard #available(iOS 17.4, *),
          let plan = try? await MLComputePlan.load(contentsOf: modelURL, configuration: config),
          case .program(let program) = plan.modelStructure, let main = program.functions["main"] else { return "unknown" }
    var cost: [String: Double] = [:]
    for op in main.block.operations {
        let device: String
        switch plan.deviceUsage(for: op)?.preferred {
        case .some(.neuralEngine): device = "ANE"
        case .some(.gpu): device = "GPU"
        case .some(.cpu): device = "CPU"
        default: continue
        }
        cost[device, default: 0] += plan.estimatedCost(of: op)?.weight ?? 0
    }
    let total = cost.values.reduce(0, +)
    guard total > 0 else { return "unknown" }  // the simulator reports no devices
    return cost.filter { $0.value / total >= 0.001 }.sorted { $0.value > $1.value }
        .map { "\($0.key) \(String(format: "%.1f", $0.value / total * 100))%" }.joined(separator: ", ")
}

/// 36 WAV files of 5.3 s (191 s in all), made once in Caches. Speed does not depend on what is said,
/// so a synthetic signal stands in for speech and no audio ships with the app.
func testClips() throws -> [URL] {
    let dir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("clips")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16_000, AVNumberOfChannelsKey: 1,
                                   AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false]
    let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false)!
    let count = 85_000
    var urls: [URL] = []
    for i in 0..<36 {
        let url = dir.appendingPathComponent(String(format: "clip%02d.wav", i))
        urls.append(url)
        if FileManager.default.fileExists(atPath: url.path) { continue }
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
        buffer.frameLength = AVAudioFrameCount(count)
        let pitch = 90.0 + Double(i) * 6
        let x = buffer.floatChannelData![0]
        for n in 0..<count {
            let s = Double(n) / 16_000
            let f = pitch * (1 + 0.1 * sin(2 * .pi * 3 * s))
            x[n] = Float(0.2 * sin(2 * .pi * f * s) + 0.1 * sin(4 * .pi * f * s) + 0.02 * Double.random(in: -1...1))
        }
        let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        try file.write(from: buffer)
    }
    return urls
}

func thermalState() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

func machine() -> String {
    var u = utsname()
    uname(&u)
    return withUnsafeBytes(of: &u.machine) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
}

/// A number that JSON prints with exactly `digits` decimals.
func rounded(_ x: Double, _ digits: Int) -> NSDecimalNumber {
    NSDecimalNumber(string: String(format: "%.\(digits)f", x))
}

func append(_ line: String) {
    let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("bench.jsonl")
    if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
    guard let handle = try? FileHandle(forWritingTo: url) else { return }
    handle.seekToEndOfFile()
    handle.write((line + "\n").data(using: .utf8)!)
    try? handle.close()
}

func pretty(_ json: String) -> String {
    guard let object = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any] else { return json }
    if let error = object["error"] { return "error: \(error)" }
    return """
    \(object["machine"] ?? "") iOS \(object["ios"] ?? "")
    units       \(object["unit"] ?? "")
    placement   \(object["placement"] ?? "")
    model       \(object["median_ms"] ?? "") ms per 3 s window, \(object["x_realtime"] ?? "")× real time
    end to end  \(object["e2e_x_realtime"] ?? "")× real time
    load        \(object["load_s"] ?? "") s
    thermal     \(object["thermal_before"] ?? "") → \(object["thermal_after"] ?? "")

    For clean numbers: plugged in, Low Power Mode off,
    one compute unit per app launch.
    """
}
