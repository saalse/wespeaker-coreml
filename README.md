# WeSpeaker Core ML

[![CI](https://github.com/saalse/wespeaker-coreml/actions/workflows/ci.yml/badge.svg)](https://github.com/saalse/wespeaker-coreml/actions/workflows/ci.yml)
[![Swift 5.9+](https://img.shields.io/badge/Swift-5.9%2B-F05138)](Package.swift)
[![Platforms](https://img.shields.io/badge/platforms-iOS%2016%2B%20%7C%20macOS%2013%2B-lightgrey)](Package.swift)
[![License: MIT](https://img.shields.io/github/license/saalse/wespeaker-coreml)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-model-FFD21E)](https://huggingface.co/saalse/wespeaker-resnet293-lm-coreml)
[![Context7](https://img.shields.io/badge/Context7-indexed-00A86B)](https://context7.com/saalse/wespeaker-coreml)

Tested on iPhone 16 and iPhone 13 Pro (iOS 27), macOS 27 (M1 Pro and M6), macOS 26 and the iOS simulator
(both in CI). Neural Engine included on every real device.

**Speaker embeddings on the Apple Neural Engine: 12 ms per 3 s of speech on an iPhone 16, with the accuracy of the PyTorch original.**

A Swift package for [WeSpeaker ResNet293-LM](https://huggingface.co/saalse/wespeaker-resnet293-lm-coreml),
the largest WeSpeaker VoxCeleb model, converted to Core ML for the Apple Neural Engine (ANE), the NPU in
iPhone, iPad and Mac. Check whether two recordings are the same person, recognise people you enrolled, or
cluster speakers after diarization. On-device AI, no server.

## Install

```swift
.package(url: "https://github.com/saalse/wespeaker-coreml", from: "0.1.0")
```

Then add `WeSpeakerCoreML` to your target. In Xcode: File › Add Package Dependencies.

## Use

```swift
import WeSpeakerCoreML

let model = try await WeSpeaker.load()          // downloads the model once (55 MB), then cached
let a = try model.embedding(contentsOf: urlA)   // any file AVFoundation reads: wav, m4a, mp3…
let b = try model.embedding(contentsOf: urlB)
print(WeSpeaker.similarity(a, b))               // higher means the same speaker
```

Recognise people you enrolled:

```swift
let prints = ["Ana": WeSpeaker.voiceprint(anaEmbeddings), "Ben": WeSpeaker.voiceprint(benEmbeddings)]
if let match = WeSpeaker.bestMatch(for: turn, in: prints, threshold: 0.5) {
    print(match.name, match.score)
}
```

- Enrol each person from several clean clips, and enrol the people you expect to confuse.
- Turns under about 1.5 s are unreliable with any model. Treat them as unknown.
- Set the threshold on your own audio. Phone codecs and rooms move it.

Compare two files from the terminal:

```bash
swift run -c release speaker-compare a.m4a b.wav
```

Measure speed and placement on your own Mac, one compute unit per run (`ane`, `gpu`, `cpu` or `all`):

```bash
swift run -c release speaker-bench ane path/to/clips/
```

On an iPhone: open `Examples/SpeakerBenchApp` in Xcode, set your team, run it on the phone and tap Run.
For clean numbers over a cable (one launch per compute unit, 3 rounds), run
`Scripts/bench-iphone.sh <device id>`. Results from your device are welcome in the issues.

To ship the model inside your app, download it with `hf download saalse/wespeaker-resnet293-lm-coreml`
and load it with `WeSpeaker(modelURL:)`. Raw samples work too: `model.embedding(of: samples)` takes
16 kHz mono `[Float]`.

## Numbers

- **Accuracy:** VoxCeleb1-O EER 0.617% on the Neural Engine, GPU and CPU alike, the same as PyTorch on
  the same 3 s windows (0.612%)
- **Placement:** 100% of the graph on the Neural Engine. Keep the default `.cpuAndNeuralEngine`: on
  iPhone the GPU is slower than the CPU. The first load takes 2.5 to 8.5 s while Core ML compiles for
  the Neural Engine, later loads about 0.1 s.
- **Speed on the Neural Engine,** median of 30 runs on idle devices, measured with `speaker-bench` and
  the same code on iPhone. End to end includes file reading and fbank.

| Device | Per 3 s window | End to end |
|---|---|---|
| M6 | 4.9 ms (612× real time) | 490× |
| iPhone 16 | 11.8 ms (253×) | 207× |
| iPhone 13 Pro | 15.0 ms (201×) | 154× |
| M1 Pro | 16.9 ms (177×) | 143× |

The evaluation, the conversion script and the pitfalls found on the way are on the
[model card](https://huggingface.co/saalse/wespeaker-resnet293-lm-coreml).

## License

Code: MIT. Model weights: CC BY 4.0, by the [WeSpeaker](https://github.com/wenet-e2e/wespeaker) team,
trained on [VoxCeleb](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/).

By [Alex Samson](https://saalse.com).
