// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "WeSpeakerCoreML",
    platforms: [.macOS(.v13), .iOS(.v16)],
    products: [
        .library(name: "WeSpeakerCoreML", targets: ["WeSpeakerCoreML"]),
        .executable(name: "speaker-compare", targets: ["speaker-compare"]),
        .executable(name: "speaker-bench", targets: ["speaker-bench"]),
    ],
    targets: [
        .target(name: "WeSpeakerCoreML"),
        .executableTarget(name: "speaker-compare", dependencies: ["WeSpeakerCoreML"]),
        .executableTarget(name: "speaker-bench", dependencies: ["WeSpeakerCoreML"]),
        .testTarget(name: "WeSpeakerCoreMLTests", dependencies: ["WeSpeakerCoreML"]),
    ]
)
