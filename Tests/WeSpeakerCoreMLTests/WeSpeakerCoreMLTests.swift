import CoreML
import Foundation
import XCTest
@testable import WeSpeakerCoreML

final class WeSpeakerCoreMLTests: XCTestCase {
    /// 1 s of three tones, the same signal the reference values were computed from
    /// (`fbank.py` in the Hugging Face repo, which matches torchaudio's Kaldi fbank).
    private func tones() -> [Float] {
        (0..<16_000).map { i in
            let n = Double(i)
            let s = 0.3 * sin(2 * .pi * 220 * n / 16_000) + 0.2 * sin(2 * .pi * 1375 * n / 16_000)
                + 0.1 * sin(2 * .pi * 3100 * n / 16_000 * (1 + n / 32_000))
            return Float(s)
        }
    }

    func testFbankMatchesReference() {
        let f = Fbank.compute(tones())
        XCTAssertEqual(f.count, 98 * 80)
        let reference: [(Int, Int, Float)] = [(0, 0, 15.6344), (0, 10, 15.8713), (5, 40, 13.9966),
                                              (50, 20, 12.8554), (97, 79, 14.9970), (30, 65, 15.8103)]
        for (t, b, v) in reference {
            XCTAssertEqual(f[t * 80 + b], v, accuracy: 2e-3, "frame \(t), bin \(b)")
        }
    }

    func testFrameCount() {
        XCTAssertEqual(Fbank.frameCount(48_000), 298)
        XCTAssertEqual(Fbank.frameCount(399), 0)
    }

    func testWindows() {
        XCTAssertEqual(WeSpeaker.windows([1, 2]).map(\.count), [48_000])
        XCTAssertEqual(WeSpeaker.windows([Float](repeating: 0, count: 48_000)).count, 1)
        XCTAssertEqual(WeSpeaker.windows([Float](repeating: 0, count: 100_000)).count, 3)  // 0, 3 s, end-aligned
        XCTAssertEqual(WeSpeaker.windows([Float](repeating: 0, count: 96_000)).count, 2)
        XCTAssertTrue(WeSpeaker.windows([]).isEmpty)
    }

    func testBestMatchPicksClosestAboveThreshold() {
        func vector(_ values: [Int: Float]) -> [Float] {
            var v = [Float](repeating: 0, count: WeSpeaker.dimension)
            for (i, x) in values { v[i] = x }
            return v
        }
        let a = vector([0: 1]), b = vector([1: 1])
        let prints = ["a": a, "b": b]
        XCTAssertEqual(WeSpeaker.bestMatch(for: vector([0: 0.9, 1: 0.1]), in: prints, threshold: 0.5)?.name, "a")
        XCTAssertNil(WeSpeaker.bestMatch(for: vector([2: 1]), in: prints, threshold: 0.5))
        XCTAssertEqual(WeSpeaker.voiceprint([a, vector([0: 3])]), a)
    }

    /// Runs only with WESPEAKER_MODEL=/path/to/WeSpeakerResNet293LM.mlpackage (or .mlmodelc).
    func testModelOnAllComputeUnits() throws {
        guard let path = ProcessInfo.processInfo.environment["WESPEAKER_MODEL"] else {
            throw XCTSkip("set WESPEAKER_MODEL to run the model test")
        }
        let url = URL(fileURLWithPath: path)
        let x = tones()
        var embeddings: [[Float]] = []
        for units in [MLComputeUnits.cpuAndNeuralEngine, .cpuAndGPU, .cpuOnly] {
            let e = try WeSpeaker(modelURL: url, computeUnits: units).embedding(of: x)
            XCTAssertEqual(e.count, 256)
            embeddings.append(e)
        }
        XCTAssertGreaterThan(WeSpeaker.similarity(embeddings[0], embeddings[1]), 0.999)
        XCTAssertGreaterThan(WeSpeaker.similarity(embeddings[0], embeddings[2]), 0.999)
    }
}
