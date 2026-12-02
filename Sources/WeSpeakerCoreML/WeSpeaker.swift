import Accelerate
import CoreML
import Foundation

/// WeSpeaker ResNet293-LM speaker embeddings on the Apple Neural Engine.
///
///     let model = try await WeSpeaker.load()
///     let a = try model.embedding(contentsOf: urlA)
///     let b = try model.embedding(contentsOf: urlB)
///     print(WeSpeaker.similarity(a, b))   // higher means same speaker
public final class WeSpeaker {
    public static let sampleRate = 16_000
    /// The model sees exactly 3 s per prediction.
    public static let windowSamples = 48_000
    public static let dimension = 256
    static let numFrames = 298

    private let model: MLModel

    /// Downloads the model from Hugging Face on first use (55 MB), then loads it from the cache.
    public static func load(source: ModelSource = .default,
                            computeUnits: MLComputeUnits = .cpuAndNeuralEngine) async throws -> WeSpeaker {
        try WeSpeaker(modelURL: try await downloadModel(source: source), computeUnits: computeUnits)
    }

    /// Downloads and compiles the model once, then returns the cached `.mlmodelc`. Call it early to prefetch.
    public static func downloadModel(source: ModelSource = .default) async throws -> URL {
        try await ModelStore.compiledModel(for: source)
    }

    /// Loads a local `.mlpackage` (compiled on the fly) or a compiled `.mlmodelc`.
    public init(modelURL: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        let url = modelURL.pathExtension == "mlpackage" ? try MLModel.compileModel(at: modelURL) : modelURL
        model = try MLModel(contentsOf: url, configuration: config)
    }

    /// Embedding of an audio file in any format AVFoundation reads. Converted to 16 kHz mono.
    public func embedding(contentsOf url: URL) throws -> [Float] {
        try embedding(of: AudioLoader.samples(contentsOf: url))
    }

    /// L2-normalised embedding of 16 kHz mono samples in [-1, 1]: the mean of the 3 s window embeddings.
    /// Audio up to 3 s is repeated to fill one window.
    public func embedding(of samples: [Float], hopSeconds: Double = 3) throws -> [Float] {
        guard !samples.isEmpty else { throw WeSpeakerError.emptyAudio }
        var sum = [Float](repeating: 0, count: Self.dimension)
        for window in Self.windows(samples, hopSeconds: hopSeconds) {
            vDSP.add(sum, try windowEmbedding(window), result: &sum)
        }
        return Self.normalized(sum)
    }

    /// L2-normalised embedding of exactly 3 s (48,000 samples).
    public func windowEmbedding(_ window: [Float]) throws -> [Float] {
        precondition(window.count == Self.windowSamples, "a window is exactly 48,000 samples")
        let feats = Fbank.compute(window)
        let input = try MLMultiArray(shape: [1, NSNumber(value: Self.numFrames), NSNumber(value: Fbank.numBins)],
                                     dataType: .float32)
        feats.withUnsafeBytes { input.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["fbank": input]))
        guard let e = out.featureValue(for: "embedding")?.multiArrayValue else { throw WeSpeakerError.noEmbedding }
        return Self.normalized((0..<Self.dimension).map { e[$0].floatValue })
    }

    /// Cosine similarity of two embeddings, from -1 to 1.
    public static func similarity(_ a: [Float], _ b: [Float]) -> Float {
        vDSP.dot(a, b) / (sqrt(vDSP.sumOfSquares(a)) * sqrt(vDSP.sumOfSquares(b)))
    }

    /// One print per person from several of their embeddings.
    public static func voiceprint(_ embeddings: [[Float]]) -> [Float] {
        precondition(!embeddings.isEmpty, "need at least one embedding")
        var sum = [Float](repeating: 0, count: dimension)
        for e in embeddings { vDSP.add(sum, normalized(e), result: &sum) }
        return normalized(sum)
    }

    /// The closest enrolled print above `threshold`, or nil. Score against every print you have:
    /// a threshold on one print alone lets sound-alike voices through. Set the threshold on your own audio.
    public static func bestMatch(for embedding: [Float], in prints: [String: [Float]],
                                 threshold: Float) -> (name: String, score: Float)? {
        let best = prints.map { (name: $0.key, score: similarity(embedding, $0.value)) }.max { $0.score < $1.score }
        guard let best, best.score >= threshold else { return nil }
        return best
    }

    /// 3 s windows: one repeated window for short audio, otherwise every `hopSeconds`,
    /// plus a last window aligned to the end when a tail is left over.
    public static func windows(_ x: [Float], hopSeconds: Double = 3) -> [[Float]] {
        guard !x.isEmpty else { return [] }
        if x.count <= windowSamples {
            var w = [Float]()
            w.reserveCapacity(windowSamples + x.count)
            while w.count < windowSamples { w.append(contentsOf: x) }
            return [Array(w.prefix(windowSamples))]
        }
        let hop = max(1, Int(hopSeconds * Double(sampleRate)))
        var starts = Array(stride(from: 0, through: x.count - windowSamples, by: hop))
        if starts.last! + windowSamples < x.count { starts.append(x.count - windowSamples) }
        return starts.map { Array(x[$0..<($0 + windowSamples)]) }
    }

    static func normalized(_ v: [Float]) -> [Float] {
        let n = sqrt(vDSP.sumOfSquares(v))
        return n > 0 ? vDSP.divide(v, n) : v
    }
}

public enum WeSpeakerError: Error, LocalizedError {
    case noEmbedding, emptyAudio, download(String)

    public var errorDescription: String? {
        switch self {
        case .noEmbedding: return "the model returned no embedding"
        case .emptyAudio: return "the audio has no samples"
        case .download(let s): return "model download failed: \(s)"
        }
    }
}
