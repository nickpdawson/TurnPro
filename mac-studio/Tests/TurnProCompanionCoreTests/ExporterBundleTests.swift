import Compression
import Foundation
import simd
import Testing
@testable import TurnProCompanionCore

/// Bundles shaped like the reference exporter's output: per-frame states with
/// unavailable frames, no `rest_offsets_m` but a listed rig, per-frame slope
/// pitch under `placement`, extra manifest keys, and a video linked from
/// outside the bundle.
@Suite("Exporter-shaped bundles")
struct ExporterBundleTests {
    let demo = SyntheticDemoBundleFactory.make()
    static let placeholderFrames = 12
    static let nullPitchFrame = 50

    func editJSON(_ url: URL, _ edit: (inout [String: Any]) -> Void) throws {
        var obj = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        edit(&obj)
        try JSONSerialization.data(withJSONObject: obj).write(to: url)
    }

    /// Returns the bundle directory and a scratch directory outside it.
    func exporterBundle() throws -> (dir: URL, outside: URL) {
        let dir = try TestPaths.tempDir("exporter")
        let outside = try TestPaths.tempDir("media")
        try SceneBundleWriter.write(demo.bundle, to: dir)
        let n = demo.bundle.track.frameCount
        try editJSON(dir.appendingPathComponent("soma_track_77j.json")) { doc in
            doc["provenance"] = "estimated"
            doc.removeValue(forKey: "rest_offsets_m")
            var states = [String](repeating: "estimated", count: n)
            for i in 0..<Self.placeholderFrames { states[i] = "unavailable" }
            states[100] = "measured"
            doc["frame_states"] = states
            var pitches: [Any] = (0..<n).map { _ in 30.0 }
            pitches[Self.nullPitchFrame] = NSNull()
            doc["placement"] = ["method": "anchor feet on the trajectory", "slope_pitch_deg": pitches, "yaw_smoothing_hz": 0.5]
            doc["conventions"] = ["frame": "scene frame, Y up, metres"]
            doc["qa"] = ["root_spike_frames": [3]]
        }
        try editJSON(dir.appendingPathComponent("turns.json")) { $0["provenance"] = "estimated" }
        try editJSON(dir.appendingPathComponent("manifest.json")) { m in
            m["provenance"] = ["imu": "measured", "lidar": "measured", "pose_3d": "estimated", "turns": "estimated", "coaching": "interpreted", "per_ski_force": "unavailable"]
            var assets = m["assets"] as! [String: Any]
            assets["soma_rig_usdz"] = "soma_rest_rig.usdz"
            m["assets"] = assets
            m["video_filename"] = "clip.mp4"
            m["scene_frame"] = ["up_axis": "Y", "meters_per_unit": 1.0]
            m["qa"] = ["soma_extract": ["frames": n]]
            m["exporter_version"] = "test/0"
        }
        try Data("not a real usdz".utf8).write(to: dir.appendingPathComponent("soma_rest_rig.usdz"))
        let clip = outside.appendingPathComponent("clip.mp4")
        try Data(repeating: 1, count: 64).write(to: clip)
        try FileManager.default.createSymbolicLink(at: dir.appendingPathComponent("clip.mp4"), withDestinationURL: clip)
        return (dir, outside)
    }

    @Test func loadsWithUnavailableFramesHidden() throws {
        let (dir, outside) = try exporterBundle()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }
        let b = try SceneBundleLoader.load(from: dir)
        let track = b.track
        #expect(track.frameStates?.count == track.frameCount)
        #expect(!track.isDrawable(0))
        #expect(!track.isDrawable(Self.placeholderFrames - 1))
        #expect(track.isDrawable(Self.placeholderFrames))
        // A frame can never claim more than the track.
        #expect(track.frameState(100) == .estimated)
        #expect(b.warnings.contains { $0.contains("\(Self.placeholderFrames) of \(track.frameCount) frames have no pose") })

        let t0 = b.timeline.seconds(forFrame: 0)
        let s0 = b.poseSample(at: t0, interpolate: false)
        #expect(s0.pose == nil && s0.state == .unavailable)
        // Interpolating out of a placeholder frame is still unavailable.
        let edge = (b.timeline.seconds(forFrame: Self.placeholderFrames - 1) + b.timeline.seconds(forFrame: Self.placeholderFrames)) / 2
        #expect(b.poseSample(at: edge, interpolate: true).pose == nil)
        let live = b.poseSample(at: b.timeline.seconds(forFrame: 40), interpolate: false)
        #expect(live.pose != nil && live.state == .estimated)
        #expect(b.track.drawableRootPositions.count == track.frameCount - Self.placeholderFrames)
    }

    @Test func guessedBonesCapReadoutsUntilTheRigProvidesThem() throws {
        let (dir, outside) = try exporterBundle()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }
        var b = try SceneBundleLoader.load(from: dir)
        #expect(b.somaRigURL != nil)
        #expect(b.track.restSource == .guessed)
        // The warning shows even though a rig is listed.
        #expect(b.warnings.contains(OutboardSceneBundle.guessedBonesWarning))
        let sample = b.poseSample(at: b.timeline.seconds(forFrame: 40), interpolate: false)
        #expect(b.metricState(sample) == .interpreted)

        // A rig that misses joints changes nothing.
        var partial: [String: SIMD3<Float>] = [:]
        for (i, name) in demo.bundle.track.jointNames.enumerated().dropFirst().dropLast() { partial[name] = demo.bundle.track.restOffsets[i] }
        let appliedPartial = b.applyRigRestOffsets(partial)
        #expect(!appliedPartial)
        #expect(b.track.restSource == .guessed)

        // Rig translations keyed by USD path leaf are accepted.
        var full: [String: SIMD3<Float>] = [:]
        for (i, name) in demo.bundle.track.jointNames.enumerated().dropFirst() { full["Root/Skel/\(name)"] = demo.bundle.track.restOffsets[i] }
        let appliedFull = b.applyRigRestOffsets(full)
        #expect(appliedFull)
        #expect(b.track.restSource == .rig)
        #expect(!b.warnings.contains(OutboardSceneBundle.guessedBonesWarning))
        let after = b.poseSample(at: b.timeline.seconds(forFrame: 40), interpolate: false)
        #expect(b.metricState(after) == .estimated)
        // With the real bone lengths the pose matches the source track.
        let expected = demo.bundle.track.pose(lower: 40)
        let got = try #require(after.pose)
        #expect(zip(got.positions, expected.positions).allSatisfy { simd_distance($0, $1) < 1e-4 })
        // Unavailable frames stay unavailable whatever the bone lengths.
        #expect(b.metricState(b.poseSample(at: 0, interpolate: false)) == .unavailable)
    }

    @Test func slopeComesFromPerFramePitch() throws {
        let (dir, outside) = try exporterBundle()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }
        let b = try SceneBundleLoader.load(from: dir)
        let slope = b.slopeProfile
        #expect(slope.source == .perFrame)
        // Measured LiDAR sampled along an estimated path is estimated.
        #expect(slope.provenance == .estimated)
        #expect(slope.pitchDeg(at: b.timeline.seconds(forFrame: 40)) == 30)
        #expect(slope.pitchDeg(at: b.timeline.seconds(forFrame: Self.nullPitchFrame)) == nil)
        #expect(slope.pitchDeg(at: b.timeline.seconds(forFrame: 0)) == nil)
    }

    @Test func linkedVideoOpensButOnlyAsARegularFile() throws {
        let (dir, outside) = try exporterBundle()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }
        let b = try SceneBundleLoader.load(from: dir)
        #expect(b.videoURL?.lastPathComponent == "clip.mp4")
        #expect(!b.warnings.contains { $0.contains("clip.mp4") })

        // A link to a directory is not a video.
        let link = dir.appendingPathComponent("clip.mp4")
        try FileManager.default.removeItem(at: link)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: outside)
        let b2 = try SceneBundleLoader.load(from: dir)
        #expect(b2.videoURL == nil)
        #expect(b2.warnings.contains { $0.contains("clip.mp4") })

        // Other assets still may not link outside.
        #expect(throws: SceneBundleError.self) { try PathSafety.resolveVideo("../clip.mp4", in: dir) }
        let sub = outside.appendingPathComponent("sub")
        try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: true)
        try Data([1]).write(to: sub.appendingPathComponent("v.mp4"))
        try FileManager.default.createSymbolicLink(at: dir.appendingPathComponent("media"), withDestinationURL: sub)
        // The parent directory is a link that leaves the bundle.
        #expect(throws: SceneBundleError.unsafePath("media/v.mp4")) { try PathSafety.resolveVideo("media/v.mp4", in: dir) }
    }

    @Test func writerKeepsFrameStatesAndPlacement() throws {
        let (dir, outside) = try exporterBundle()
        let again = try TestPaths.tempDir("again")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
            try? FileManager.default.removeItem(at: again)
        }
        let b = try SceneBundleLoader.load(from: dir)
        try SceneBundleWriter.write(b, to: again)
        let c = try SceneBundleLoader.load(from: again)
        #expect(c.track.frameStates == b.track.frameStates)
        #expect(c.placement == b.placement)
        #expect(c.track.restSource == .guessed)
    }

    @Test func frameStatesMustMatchFrameCount() throws {
        let (dir, outside) = try exporterBundle()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }
        try editJSON(dir.appendingPathComponent("soma_track_77j.json")) { $0["frame_states"] = ["estimated"] }
        #expect(throws: SceneBundleError.self) { try SceneBundleLoader.load(from: dir) }
    }
}

@Suite("Joint naming and placeholder frames")
struct JointNamingTests {
    /// SOMA calls the hip `LeftLeg`; Mixamo calls the knee that.
    @Test func hipsAreFoundFromTheFootChain() throws {
        let soma = ["Hips", "Spine1", "Chest", "LeftShoulder", "LeftArm", "RightShoulder", "RightArm",
                    "LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"]
        let somaParents = [-1, 0, 1, 2, 3, 2, 5, 0, 7, 8, 0, 10, 11]
        let r = try #require(JointRoles(jointNames: soma, parentIndices: somaParents))
        #expect(soma[r.leftHip] == "LeftLeg" && soma[r.rightHip] == "RightLeg")
        #expect(soma[r.leftShoulder] == "LeftArm" && soma[r.leftFoot] == "LeftFoot")
        let guessed = RestOffsetHeuristic.offsets(for: soma, parents: somaParents)
        #expect(guessed[7].x > 0 && guessed[10].x < 0)

        let mixamo = ["Hips", "Spine", "LeftArm", "RightArm", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot"]
        let mixParents = [-1, 0, 1, 1, 0, 4, 5, 0, 7, 8]
        let m = try #require(JointRoles(jointNames: mixamo, parentIndices: mixParents))
        #expect(mixamo[m.leftHip] == "LeftUpLeg" && mixamo[m.rightHip] == "RightUpLeg")
    }

    func placeholderTrack() throws -> SomaTrack {
        let n = 10
        var root: [Float] = []
        for f in 0..<n {
            root += f < 3 ? [100, 0, -100] : [0, 0, Float(f)]
        }
        let identity: [Float] = [0, 0, 0, 1]
        return try SomaTrack(
            jointNames: ["Hips", "Spine"],
            parentIndices: [-1, 0],
            frameCount: n,
            rootTranslation: root,
            rootRotation: Array((0..<n).map { _ in identity }.joined()),
            jointRotations: Array((0..<(n * 2)).map { _ in identity }.joined()),
            jointOcclusion: [Float](repeating: 0, count: n * 2),
            comWorld: root,
            restOffsets: [.zero, SIMD3(0, 0.3, 0)],
            provenance: .estimated,
            frameStates: (0..<n).map { $0 < 3 ? .unavailable : .estimated }
        )
    }

    @Test func placeholderFramesDoNotBendDirections() throws {
        let track = try placeholderTrack()
        #expect(simd_distance(TrackKinematics.fallLine(track: track), SIMD3(0, 0, 1)) < 1e-5)
        #expect(simd_distance(TrackKinematics.travelDirection(track: track, frame: 3), SIMD3(0, 0, 1)) < 1e-5)
        #expect(track.drawableRootPositions.count == 7)
        let tl = try FrameTimeline(ptsSeconds: (0..<10).map { Double($0) / 10 }, sourceState: .measured)
        #expect(track.sample(timeline: tl, at: 0.25, interpolate: true).pose == nil)
        #expect(track.sample(timeline: tl, at: 0.3, interpolate: false).pose != nil)
        #expect(track.sample(timeline: tl, at: 0.35, interpolate: true).state == .estimated)
        let slope = SlopeProfile(perFrame: (0..<10).map { _ in 20.0 }, timeline: tl, track: track, lidar: .measured)
        #expect(slope.pitchDeg(at: 0.1) == nil && slope.pitchDeg(at: 0.5) == 20)
        #expect(slope.provenance == .estimated)
        #expect(SlopeProfile(perFrame: [20], timeline: tl, track: track, lidar: .measured).source == .none)
    }
}

@Suite("Zip central directory checks")
struct ZipDirectoryTests {
    struct Entry {
        var name: String
        var mode: UInt32 = 0o100644
        var data = Data("x".utf8)
        var declaredSize: UInt32?
        /// Name written in the local header when it differs from the central one.
        var localName: String?
        var host = 3
        var flags = 0
        /// 0 = stored, 8 = deflated (`data` then holds the raw deflate bytes).
        var method = 0
        /// Compressed size written in the local header when it differs.
        var localCompressedSize: UInt32?
        var localFlags: Int?
        /// Bytes written after the data, for flag bit 3 entries.
        var descriptor = Data()
    }

    /// A signed data descriptor (CRC zero, like the rest of these archives).
    static func descriptor(size: Int, signed: Bool = true, listedSize: Int? = nil) -> Data {
        var d = Data()
        func le32(_ v: Int) { for s in [0, 8, 16, 24] { d.append(UInt8((v >> s) & 0xff)) } }
        if signed { le32(0x0807_4b50) }
        le32(0); le32(listedSize ?? size); le32(listedSize ?? size)
        return d
    }

    /// Raw deflate bytes, as a zip stores them.
    static func deflate(_ input: Data) -> Data {
        let cap = input.count + 1024
        var out = Data(count: cap)
        let n = out.withUnsafeMutableBytes { dst in
            input.withUnsafeBytes { src in
                compression_encode_buffer(
                    dst.bindMemory(to: UInt8.self).baseAddress!, cap,
                    src.bindMemory(to: UInt8.self).baseAddress!, input.count,
                    nil, COMPRESSION_ZLIB)
            }
        }
        return out.prefix(n)
    }

    /// A minimal zip, stored unless an entry says otherwise. CRCs are zero: these archives
    /// only exercise the checks that run before extraction.
    /// `prefix` is written before the first entry and is not listed in the
    /// central directory, like a hidden local entry.
    static func zipData(_ entries: [Entry], prefix: Data = Data()) -> Data {
        var out = prefix
        var central = Data()
        func le16(_ v: Int, _ d: inout Data) { d.append(UInt8(v & 0xff)); d.append(UInt8((v >> 8) & 0xff)) }
        func le32(_ v: UInt32, _ d: inout Data) { for s in [0, 8, 16, 24] { d.append(UInt8((v >> UInt32(s)) & 0xff)) } }
        for e in entries {
            let offset = UInt32(out.count)
            let name = Data(e.name.utf8)
            let local = Data((e.localName ?? e.name).utf8)
            let size = UInt32(e.data.count)
            le32(0x0403_4b50, &out); le16(20, &out); le16(e.localFlags ?? e.flags, &out); le16(e.method, &out); le16(0, &out); le16(0, &out)
            le32(0, &out); le32(e.localCompressedSize ?? size, &out); le32(e.declaredSize ?? size, &out); le16(local.count, &out); le16(0, &out)
            out.append(local); out.append(e.data); out.append(e.descriptor)
            le32(0x0201_4b50, &central); le16((e.host << 8) | 20, &central); le16(20, &central); le16(e.flags, &central); le16(e.method, &central)
            le16(0, &central); le16(0, &central); le32(0, &central); le32(size, &central); le32(e.declaredSize ?? size, &central)
            le16(name.count, &central); le16(0, &central); le16(0, &central); le16(0, &central); le16(0, &central)
            le32(e.mode << 16, &central); le32(offset, &central); central.append(name)
        }
        let cdOffset = UInt32(out.count)
        out.append(central)
        le32(0x0605_4b50, &out); le16(0, &out); le16(0, &out); le16(entries.count, &out); le16(entries.count, &out)
        le32(UInt32(central.count), &out); le32(cdOffset, &out); le16(0, &out)
        return out
    }

    func check(_ entries: [Entry], maxEntries: Int = 100, maxBytes: UInt64 = 1 << 20) throws {
        let dir = try TestPaths.tempDir("zipdir")
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("a.zip")
        try Self.zipData(entries).write(to: url)
        try ZipDirectory.check(url, maxEntries: maxEntries, maxTotalBytes: maxBytes)
    }

    @Test func plainEntriesPass() throws {
        try check([Entry(name: "bundle/", mode: 0o040755, data: Data()), Entry(name: "bundle/manifest.json")])
        let list = try ZipDirectory.entries(Self.zipData([Entry(name: "a.txt"), Entry(name: "l", mode: 0o120777)]))
        #expect(list.map(\.name) == ["a.txt", "l"])
        #expect(list.map(\.isSymlink) == [false, true])
    }

    @Test(arguments: ["../evil.txt", "/tmp/evil.txt", "a/../../evil.txt", "a\\..\\evil.txt", "~/evil.txt"])
    func unsafeNamesAreRefusedBeforeExtraction(name: String) {
        #expect(throws: SceneBundleError.unsafePath(name)) { try check([Entry(name: name)]) }
    }

    @Test func symlinkEntriesAreRefused() {
        #expect(throws: SceneBundleError.unsafePath("link")) {
            try check([Entry(name: "link", mode: 0o120777, data: Data("/etc".utf8)), Entry(name: "link/passwd")])
        }
    }

    @Test func localHeadersMustMatchTheCentralDirectory() {
        #expect(throws: SceneBundleError.archive("local and central names differ for manifest.json")) {
            try check([Entry(name: "manifest.json", localName: "../../evil.json")])
        }
    }

    /// ditto walks local headers in file order, so an entry the central
    /// directory does not list would dodge every check.
    @Test func unlistedLocalEntriesAreRefused() throws {
        let hidden = Self.zipData([Entry(name: "hidden.bin", data: Data(repeating: 0, count: 64))])
        let localOnly = hidden.prefix(30 + "hidden.bin".utf8.count + 64)
        let dir = try TestPaths.tempDir("zipdir")
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("a.zip")
        try Self.zipData([Entry(name: "a.txt")], prefix: Data(localOnly)).write(to: url)
        #expect(throws: SceneBundleError.archive("archive holds data the directory does not list")) {
            try ZipDirectory.check(url, maxEntries: 100, maxTotalBytes: 1 << 20)
        }
        #expect(throws: SceneBundleError.archive("encrypted archives are not supported")) {
            try check([Entry(name: "a.txt", flags: 1)])
        }
    }

    @Test func symlinksFromAnyUnixLikeHostAreRefused() {
        #expect(throws: SceneBundleError.unsafePath("link")) { try check([Entry(name: "link", mode: 0o120777, host: 19)]) }
        #expect(throws: SceneBundleError.unsafePath("link")) { try check([Entry(name: "link", mode: 0o120777, host: 0)]) }
    }

    @Test func deflatedEntriesPass() throws {
        let text = Data(String(repeating: "hello ", count: 100).utf8)
        try check([Entry(name: "a.txt", data: Self.deflate(text), declaredSize: UInt32(text.count), method: 8)])
    }

    /// ditto ends a deflated entry where its deflate stream ends, so bytes
    /// after the stream could hold an entry the directory never lists.
    @Test func dataAfterADeflateStreamIsRefused() {
        let visible = Data("visible\n".utf8)
        let hidden = Self.zipData([Entry(name: "hidden.txt", data: Data("secret\n".utf8))])
        let payload = Self.deflate(visible) + hidden.prefix(30 + "hidden.txt".utf8.count + 7)
        #expect(throws: SceneBundleError.archive("deflated entry a.txt does not match its listed sizes")) {
            try check([Entry(name: "a.txt", data: payload, declaredSize: UInt32(visible.count), method: 8)])
        }
    }

    /// The listed size is what the caps count, so it must be what ditto writes.
    @Test func deflateBombsAreRefused() {
        let zeros = Data(count: 200_000)
        #expect(throws: SceneBundleError.archive("deflated entry a.txt does not match its listed sizes")) {
            try check([Entry(name: "a.txt", data: Self.deflate(zeros), declaredSize: 8, method: 8)])
        }
    }

    @Test func entryHeadersMustAgree() {
        #expect(throws: SceneBundleError.archive("local and central sizes differ for a.txt")) {
            try check([Entry(name: "a.txt", data: Data("abcdef".utf8), localCompressedSize: 2)])
        }
        #expect(throws: SceneBundleError.archive("stored entry a.txt has mismatched sizes")) {
            try check([Entry(name: "a.txt", declaredSize: 9)])
        }
        #expect(throws: SceneBundleError.archive("only stored and deflated zip entries are supported")) {
            try check([Entry(name: "a.txt", method: 12)])
        }
    }

    /// ditto needs the descriptor signature to find the next entry.
    @Test func dataDescriptorsMustBeSignedAndMatch() throws {
        let data = Data("abc".utf8)
        try check([Entry(name: "a.txt", data: data, flags: 8, descriptor: Self.descriptor(size: 3)), Entry(name: "b.txt")])
        let refused = SceneBundleError.archive("data descriptor for a.txt does not match the directory")
        #expect(throws: refused) {
            try check([Entry(name: "a.txt", data: data, flags: 8, descriptor: Self.descriptor(size: 3, signed: false)), Entry(name: "b.txt")])
        }
        #expect(throws: refused) {
            try check([Entry(name: "a.txt", data: data, flags: 8, descriptor: Self.descriptor(size: 3, listedSize: 2)), Entry(name: "b.txt")])
        }
        #expect(throws: refused) { try check([Entry(name: "a.txt", data: data, flags: 8)]) }
        #expect(throws: SceneBundleError.archive("local and central headers differ for a.txt")) {
            try check([Entry(name: "a.txt", data: data, flags: 8, localFlags: 0, descriptor: Self.descriptor(size: 3))])
        }
    }

    @Test func sizeAndCountCaps() {
        let zeros = Data(count: 2_000_000)
        #expect(throws: SceneBundleError.archive("archive unpacks to more than the studio accepts")) {
            try check([Entry(name: "big.bin", data: Self.deflate(zeros), declaredSize: UInt32(zeros.count), method: 8)], maxBytes: 1_000_000)
        }
        #expect(throws: SceneBundleError.self) { try check((0..<5).map { Entry(name: "f\($0)") }, maxEntries: 4) }
        #expect(throws: SceneBundleError.self) { _ = try ZipDirectory.entries(Data("PK".utf8)) }
    }

    @Test func extractRefusesAnExistingDestination() throws {
        let dir = try TestPaths.tempDir("zipdest")
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("a.zip")
        try Self.zipData([Entry(name: "manifest.json")]).write(to: url)
        #expect(throws: SceneBundleError.archive("destination already exists")) { try BundleArchive.extract(zip: url, to: dir) }
    }
}

/// Loads a real exporter bundle when `TP_REAL_BUNDLE` points at one. Skipped
/// otherwise; no real clip lives in this repository.
@Suite("Real exporter bundle (opt-in)")
struct RealBundleTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TP_REAL_BUNDLE"] != nil))
    func loadsRealBundle() throws {
        let path = try #require(ProcessInfo.processInfo.environment["TP_REAL_BUNDLE"])
        var root = URL(fileURLWithPath: path)
        if root.pathExtension == "zip" {
            let out = FileManager.default.temporaryDirectory.appendingPathComponent("tpcs-real-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: out) }
            root = try BundleArchive.extract(zip: root, to: out)
            let b = try SceneBundleLoader.load(from: root)
            print("real zip: frames \(b.track.frameCount)")
            return
        }
        let b = try SceneBundleLoader.load(from: root)
        let track = b.track
        let roles = try #require(JointRoles(track: track), "hip, shoulder and foot joints not found")
        let drawable = (0..<track.frameCount).filter(track.isDrawable)
        let first = try #require(drawable.first)
        let sample = b.poseSample(at: b.timeline.seconds(forFrame: first + 10), interpolate: false)
        let pose = try #require(sample.pose)
        let hipWidth = simd_distance(pose.positions[roles.leftHip], pose.positions[roles.rightHip])
        let slope = b.slopeProfile
        print("real bundle: frames \(track.frameCount), drawable \(drawable.count), rest \(track.restSource), pose \(sample.state), metric \(b.metricState(sample)), hip width \(hipWidth) m, slope \(slope.source) \(slope.provenance) \(slope.pitchDeg(at: b.timeline.seconds(forFrame: first + 10)) ?? .nan) deg, warnings \(b.warnings.count)")
        for w in b.warnings { print("  warning: \(w)") }
        #expect(b.poseSample(at: b.timeline.seconds(forFrame: 0), interpolate: false).pose == nil || track.isDrawable(0))
        #expect(sample.state <= .estimated)
    }
}
