import Accelerate
import Foundation

/// Kaldi log-mel filterbank as WeSpeaker computes it for inference:
/// 80 bins, 25 ms Hamming frames every 10 ms, samples scaled by 32768, `snip_edges=true`.
/// The model applies per-window mean normalisation (CMN) itself.
public enum Fbank {
    public static let sampleRate = 16_000
    public static let numBins = 80
    static let frameLength = 400, frameShift = 160, numFFTBins = 256

    /// Number of frames for `sampleCount` samples (298 for 3 s).
    public static func frameCount(_ sampleCount: Int) -> Int {
        sampleCount < frameLength ? 0 : 1 + (sampleCount - frameLength) / frameShift
    }

    /// Log-mel energies of 16 kHz mono samples in [-1, 1], row-major (frames, 80).
    public static func compute(_ x: [Float]) -> [Float] {
        let frames = frameCount(x.count)
        guard frames > 0 else { return [] }
        var framed = [Float](repeating: 0, count: frames * frameLength)
        var f = [Float](repeating: 0, count: frameLength)
        var p = [Float](repeating: 0, count: frameLength)
        for t in 0..<frames {
            let start = t * frameShift
            for n in 0..<frameLength { f[n] = x[start + n] * 32768 }
            vDSP.add(-vDSP.mean(f), f, result: &f)  // remove DC offset
            p[0] = f[0] * (1 - 0.97)                 // pre-emphasis
            for n in 1..<frameLength { p[n] = f[n] - 0.97 * f[n - 1] }
            vDSP.multiply(p, hamming, result: &p)
            framed.replaceSubrange((t * frameLength)..<((t + 1) * frameLength), with: p)
        }
        // Real DFT of each frame zero-padded to 512, bins 0...255 (Kaldi drops the Nyquist bin).
        var re = [Float](repeating: 0, count: frames * numFFTBins), im = re
        vDSP_mmul(framed, 1, dft.cos, 1, &re, 1, vDSP_Length(frames), vDSP_Length(numFFTBins), vDSP_Length(frameLength))
        vDSP_mmul(framed, 1, dft.sin, 1, &im, 1, vDSP_Length(frames), vDSP_Length(numFFTBins), vDSP_Length(frameLength))
        var power = [Float](repeating: 0, count: re.count)
        vDSP.multiply(re, re, result: &power)
        vDSP.add(multiplication: (im, im), power, result: &power)
        var energies = [Float](repeating: 0, count: frames * numBins)
        vDSP_mmul(power, 1, melBanks, 1, &energies, 1, vDSP_Length(frames), vDSP_Length(numBins), vDSP_Length(numFFTBins))
        vDSP.clip(energies, to: Float.ulpOfOne...Float.greatestFiniteMagnitude, result: &energies)
        return vForce.log(energies)
    }

    static let hamming: [Float] = (0..<frameLength).map {
        Float(0.54 - 0.46 * cos(2 * Double.pi * Double($0) / Double(frameLength - 1)))
    }

    static let dft: (cos: [Float], sin: [Float]) = {
        var c = [Float](repeating: 0, count: frameLength * numFFTBins), s = c
        for n in 0..<frameLength {
            for k in 0..<numFFTBins {
                let a = 2 * Double.pi * Double(n * k) / 512
                c[n * numFFTBins + k] = Float(cos(a))
                s[n * numFFTBins + k] = Float(sin(a))
            }
        }
        return (c, s)
    }()

    static let melBanks: [Float] = {  // (256, 80): column b is mel bin b, 20 Hz to 8 kHz
        func mel(_ f: Double) -> Double { 1127 * log(1 + f / 700) }
        let lo = mel(20), hi = mel(8000), delta = (hi - lo) / Double(numBins + 1)
        var w = [Float](repeating: 0, count: numFFTBins * numBins)
        for k in 0..<numFFTBins {
            let m = mel(Double(k) * 16_000 / 512)
            for b in 0..<numBins {
                let l = lo + Double(b) * delta, c = l + delta, r = l + 2 * delta
                w[k * numBins + b] = Float(max(0, min((m - l) / (c - l), (r - m) / (r - c))))
            }
        }
        return w
    }()
}
