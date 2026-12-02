import CoreML
import Foundation

/// Where the Core ML package comes from.
public struct ModelSource: Sendable {
    public var repo: String
    public var revision: String
    public var endpoint: URL

    public init(repo: String, revision: String = "main", endpoint: URL = URL(string: "https://huggingface.co")!) {
        self.repo = repo
        self.revision = revision
        self.endpoint = endpoint
    }

    /// The Hugging Face repo with the converted model.
    public static let `default` = ModelSource(repo: "saalse/wespeaker-resnet293-lm-coreml")

    static let package = "WeSpeakerResNet293LM.mlpackage"
    static let files = ["Manifest.json", "Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin"]
}

/// Downloads, compiles and caches the model in Application Support, once per repo and revision.
enum ModelStore {
    static func compiledModel(for source: ModelSource) async throws -> URL {
        let fm = FileManager.default
        let base = try fm.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("WeSpeakerCoreML", isDirectory: true)
            .appendingPathComponent(source.repo.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
            .appendingPathComponent(source.revision, isDirectory: true)
        let compiled = base.appendingPathComponent("WeSpeakerResNet293LM.mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: compiled.path) { return compiled }

        let staging = fm.temporaryDirectory.appendingPathComponent("wespeaker-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: staging) }
        let package = staging.appendingPathComponent(ModelSource.package, isDirectory: true)
        for file in ModelSource.files {
            let remote = source.endpoint.appendingPathComponent(source.repo).appendingPathComponent("resolve")
                .appendingPathComponent(source.revision).appendingPathComponent(ModelSource.package)
                .appendingPathComponent(file)
            let (tmp, response) = try await URLSession.shared.download(from: remote)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                throw WeSpeakerError.download("\(remote.absoluteString): HTTP \((response as? HTTPURLResponse)?.statusCode ?? -1)")
            }
            let local = package.appendingPathComponent(file)
            try fm.createDirectory(at: local.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.moveItem(at: tmp, to: local)
        }
        let built = try await MLModel.compileModel(at: package)
        try fm.createDirectory(at: base, withIntermediateDirectories: true)
        if fm.fileExists(atPath: compiled.path) { try fm.removeItem(at: compiled) }
        try fm.moveItem(at: built, to: compiled)
        return compiled
    }
}
