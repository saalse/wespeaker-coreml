import AVFoundation

/// Reads any audio file AVFoundation supports and converts it to 16 kHz mono Float samples.
public enum AudioLoader {
    public static func samples(contentsOf url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(WeSpeaker.sampleRate),
                                   channels: 1, interleaved: false)!
        guard let converter = AVAudioConverter(from: file.processingFormat, to: target) else {
            throw WeSpeakerError.emptyAudio
        }
        var out = [Float]()
        let chunk: AVAudioFrameCount = 65_536
        let ratio = target.sampleRate / file.processingFormat.sampleRate
        var finished = false
        while true {
            let buffer = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: AVAudioFrameCount(Double(chunk) * ratio) + 1024)!
            var error: NSError?
            let status = converter.convert(to: buffer, error: &error) { _, inputStatus in
                if finished { inputStatus.pointee = .endOfStream; return nil }
                let input = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: chunk)!
                do { try file.read(into: input, frameCount: chunk) } catch { finished = true }
                if input.frameLength == 0 { finished = true; inputStatus.pointee = .endOfStream; return nil }
                inputStatus.pointee = .haveData
                return input
            }
            if let error { throw error }
            if buffer.frameLength > 0, let data = buffer.floatChannelData {
                out.append(contentsOf: UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
            }
            if status == .endOfStream || status == .error { break }
        }
        guard !out.isEmpty else { throw WeSpeakerError.emptyAudio }
        return out
    }
}
