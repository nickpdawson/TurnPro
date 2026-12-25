import Foundation
import zlib

public enum SceneBundleError: Error, Equatable, Sendable, LocalizedError {
    case unsupportedSchema(String)
    case invalidManifest(String)
    case invalidTurns(String)
    case invalidIMU(String)
    case unsafePath(String)
    case missingFile(String)
    case fileTooLarge(String)
    case decodeFailed(file: String, reason: String)
    case inconsistent(String)
    case archive(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedSchema(let v): "Unsupported bundle version \(v). This studio reads outboard_scene/1.0."
        case .invalidManifest(let m): "manifest.json is invalid: \(m)."
        case .invalidTurns(let m): "turns.json is invalid: \(m)."
        case .invalidIMU(let m): "imu_g25.json is invalid: \(m)."
        case .unsafePath(let p): "The bundle names a path outside itself (\(p)). It was not opened."
        case .missingFile(let f): "The bundle is missing \(f)."
        case .fileTooLarge(let f): "\(f) is larger than the studio accepts."
        case .decodeFailed(let f, let r): "Could not read \(f): \(r)."
        case .inconsistent(let m): "The bundle files disagree: \(m)."
        case .archive(let m): "Could not unpack the archive: \(m)."
        }
    }
}

/// The states the studio shows, after folding each sub-file's own claim into
/// the manifest claim. Every field is the weaker of the two.
public struct DisplayProvenance: Sendable, Equatable {
    public var timeline: ProvenanceState
    public var imu: ProvenanceState
    public var imuTimeAlignment: ProvenanceState
    public var lidar: ProvenanceState
    public var pose3D: ProvenanceState
    public var turns: ProvenanceState
    public var coaching: ProvenanceState
    public var perSkiForce: ProvenanceState
}

/// A loaded `outboard_scene/1.0` bundle, ready for the studio.
public struct OutboardSceneBundle: Sendable {
    public var rootURL: URL?
    public var manifest: OutboardSceneManifest
    public var timeline: FrameTimeline
    public var track: SomaTrack
    public var imu: IMUG25Document
    public var turns: TurnsDocument
    public var display: DisplayProvenance
    public var warnings: [String]
    public var videoURL: URL?
    public var somaRigURL: URL?
    public var terrainPlinthURL: URL?
    public var isSynthetic: Bool
    public var placement: SomaPlacement?

    /// Shown whenever the figure uses guessed bone lengths.
    public static let guessedBonesWarning = "Bone lengths are guessed from joint names until the rig loads. Separation and fore/aft are shown as Interpreted."

    public init(
        rootURL: URL?,
        manifest: OutboardSceneManifest,
        timeline: FrameTimeline,
        track: SomaTrack,
        imu: IMUG25Document,
        turns: TurnsDocument,
        warnings: [String] = [],
        videoURL: URL? = nil,
        somaRigURL: URL? = nil,
        terrainPlinthURL: URL? = nil,
        isSynthetic: Bool = false,
        placement: SomaPlacement? = nil
    ) {
        self.rootURL = rootURL
        self.manifest = manifest
        self.timeline = timeline
        self.track = track
        self.imu = imu
        self.turns = turns
        self.videoURL = videoURL
        self.somaRigURL = somaRigURL
        self.terrainPlinthURL = terrainPlinthURL
        self.isSynthetic = isSynthetic
        self.placement = placement
        var notes = warnings
        self.display = Self.reconcile(manifest: manifest, timeline: timeline, track: track, imu: imu, turns: turns, warnings: &notes)
        if track.restSource == .guessed && !notes.contains(Self.guessedBonesWarning) {
            notes.append(Self.guessedBonesWarning)
        }
        self.warnings = notes
    }

    /// Swaps guessed bone lengths for the rig's rest translations. Returns
    /// false, and changes nothing, unless every joint is covered.
    @discardableResult
    public mutating func applyRigRestOffsets(_ rigTranslations: [String: SIMD3<Float>]) -> Bool {
        guard track.restSource == .guessed, let updated = track.withRigRestOffsets(rigTranslations) else { return false }
        track = updated
        warnings.removeAll { $0 == Self.guessedBonesWarning }
        return true
    }

    /// The live skier at `seconds`. The state folds the displayed pose state
    /// with the frame's own; unavailable frames return no pose.
    public func poseSample(at seconds: Double, interpolate: Bool) -> PoseSample {
        let s = track.sample(timeline: timeline, at: seconds, interpolate: interpolate)
        return PoseSample(pose: s.pose, state: .weakest(display.pose3D, s.state))
    }

    /// State for a readout built from joint positions at `seconds`.
    public func metricState(_ sample: PoseSample, extra: ProvenanceState...) -> ProvenanceState {
        extra.reduce(ProvenanceState.weakest(sample.state, track.metricCeiling)) { .weakest($0, $1) }
    }

    static func reconcile(
        manifest: OutboardSceneManifest,
        timeline: FrameTimeline,
        track: SomaTrack,
        imu: IMUG25Document,
        turns: TurnsDocument,
        warnings: inout [String]
    ) -> DisplayProvenance {
        let p = manifest.provenance
        func fold(_ layer: String, _ m: ProvenanceState, _ f: ProvenanceState) -> ProvenanceState {
            if f != m {
                warnings.append("\(layer): manifest says \(m.rawValue), file says \(f.rawValue). Showing \(FourStateProvenance.reconcile(manifest: m, file: f).rawValue).")
            }
            return FourStateProvenance.reconcile(manifest: m, file: f)
        }
        // Pose from monocular video and turn bounds from detection are never
        // measured, whatever a bundle claims.
        func cap(_ layer: String, _ state: ProvenanceState, _ ceiling: ProvenanceState) -> ProvenanceState {
            let capped = ProvenanceState.weakest(state, ceiling)
            if capped != state {
                warnings.append("\(layer): bundle claims \(state.rawValue). Showing at most \(ceiling.rawValue).")
            }
            return capped
        }
        let imuState = fold("imu", p.imu, imu.provenance)
        let alignment = ProvenanceState.weakest(imuState, imu.timeAlignment?.state ?? imuState)
        let perSki = FourStateProvenance.perSkiForceDisplayState(claimed: p.perSkiForce)
        if p.perSkiForce != .unavailable {
            warnings.append("per_ski_force: bundle claims \(p.perSkiForce.rawValue) with no dual-foot force data. Showing unavailable.")
        }
        // A coaching read cannot be stronger than interpreted.
        let coaching = ProvenanceState.weakest(p.coaching, .interpreted)
        if coaching != p.coaching {
            warnings.append("coaching: bundle claims \(p.coaching.rawValue). Coaching reads are at most interpreted.")
        }
        return DisplayProvenance(
            timeline: timeline.sourceState,
            imu: imuState,
            imuTimeAlignment: alignment,
            lidar: p.lidar,
            pose3D: cap("pose_3d", fold("pose_3d", p.pose3D, track.provenance), Self.pose3DCeiling),
            turns: cap("turns", fold("turns", p.turns, turns.provenance), Self.turnsCeiling),
            coaching: coaching,
            perSkiForce: perSki
        )
    }

    public static let pose3DCeiling = ProvenanceState.estimated
    public static let turnsCeiling = ProvenanceState.estimated

    /// Per-frame pitch when the exporter wrote it, else per-turn means.
    public var slopeProfile: SlopeProfile {
        if let pitches = placement?.slopePitchDeg {
            let perFrame = SlopeProfile(perFrame: pitches, timeline: timeline, track: track, lidar: .weakest(display.lidar, display.pose3D))
            if perFrame.source == .perFrame { return perFrame }
        }
        return SlopeProfile(turns: turns.turns, lidar: display.lidar, turnsState: display.turns)
    }

    public func turn(at seconds: Double) -> TurnEvent? {
        turns.turns.first { $0.contains(seconds) }
    }
}

// MARK: - Loading

public enum SceneBundleLoader {
    /// JSON files above this size are refused before parsing.
    public static let maxJSONBytes = 256 * 1024 * 1024
    /// Binary track files above this size are refused before reading.
    public static let maxBinaryBytes = 2 * 1024 * 1024 * 1024

    /// Opens a bundle directory. Accepts the directory or its manifest.json.
    public static func load(from url: URL) throws -> OutboardSceneBundle {
        let root = url.lastPathComponent == "manifest.json" ? url.deletingLastPathComponent() : url
        let manifest: OutboardSceneManifest = try decodeJSON(at: root.appendingPathComponent("manifest.json"), name: "manifest.json")
        try manifest.validate()
        var warnings: [String] = []

        let timelineURL = try PathSafety.resolve(manifest.assets.timeline, in: root)
        let trackURL = try PathSafety.resolve(manifest.assets.somaTrack, in: root)
        let imuURL = try PathSafety.resolve(manifest.assets.imuG25, in: root)
        let turnsURL = try PathSafety.resolve(manifest.assets.turns, in: root)

        let timelineDoc: FrameTimelineDocument = try decodeJSON(at: timelineURL, name: manifest.assets.timeline)
        let timeline: FrameTimeline
        do {
            timeline = try FrameTimeline(document: timelineDoc, endSeconds: manifest.durationS)
        } catch {
            throw SceneBundleError.decodeFailed(file: manifest.assets.timeline, reason: "\(error)")
        }
        if timeline.lastFrameSeconds > manifest.durationS + 1e-3 {
            throw SceneBundleError.inconsistent("frame timestamps run past duration_s")
        }

        let trackDoc: SomaTrackDocument = try decodeJSON(at: trackURL, name: manifest.assets.somaTrack)
        var binary: Data?
        if let bin = trackDoc.binaryFile {
            let binURL = try PathSafety.resolve(bin, in: root)
            binary = try readFile(binURL, name: bin, limit: maxBinaryBytes)
        }
        let track: SomaTrack
        do {
            track = try SomaTrack.decode(document: trackDoc, binary: binary)
        } catch {
            throw SceneBundleError.decodeFailed(file: manifest.assets.somaTrack, reason: "\(error)")
        }
        guard track.frameCount == timeline.frameCount else {
            throw SceneBundleError.inconsistent("track has \(track.frameCount) frames, timeline has \(timeline.frameCount)")
        }
        if let states = track.frameStates {
            let missing = states.filter { $0 == .unavailable }.count
            if missing == states.count {
                warnings.append("No frame has a pose. The tracker never found the skier.")
            } else if missing > 0 {
                warnings.append("\(missing) of \(states.count) frames have no pose (the tracker had not found the skier). No figure or readout is shown on them.")
            }
        }
        if let pitches = trackDoc.placement?.slopePitchDeg, pitches.count != track.frameCount {
            warnings.append("placement.slope_pitch_deg has \(pitches.count) entries for \(track.frameCount) frames. Using per-turn slope instead.")
        }

        let imu: IMUG25Document = try decodeJSON(at: imuURL, name: manifest.assets.imuG25)
        try imu.validate()
        let turns: TurnsDocument = try decodeJSON(at: turnsURL, name: manifest.assets.turns)
        for t in turns.turns { try t.validate() }
        if Set(turns.turns.map(\.id)).count != turns.turns.count {
            throw SceneBundleError.invalidTurns("duplicate turn ids")
        }

        let rig = try optionalAsset(manifest.assets.somaRigUSDZ, in: root, warnings: &warnings)
        let plinth = try optionalAsset(manifest.assets.terrainPlinthUSDZ, in: root, warnings: &warnings)
        var video: URL?
        if let name = manifest.videoFilename {
            if let resolved = try? PathSafety.resolveVideo(name, in: root) {
                video = resolved
            } else {
                warnings.append("Video \(name) is not in the bundle. Drop the clip to pair it.")
            }
        }

        return OutboardSceneBundle(
            rootURL: root,
            manifest: manifest,
            timeline: timeline,
            track: track,
            imu: imu,
            turns: turns,
            warnings: warnings,
            videoURL: video,
            somaRigURL: rig,
            terrainPlinthURL: plinth,
            placement: trackDoc.placement
        )
    }

    static func optionalAsset(_ path: String?, in root: URL, warnings: inout [String]) throws -> URL? {
        guard let path else { return nil }
        let url = try PathSafety.resolve(path, in: root)
        guard FileManager.default.fileExists(atPath: url.path) else {
            warnings.append("\(path) is listed but missing.")
            return nil
        }
        return url
    }

    static func readFile(_ url: URL, name: String, limit: Int) throws -> Data {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        guard let size = attrs?[.size] as? Int else { throw SceneBundleError.missingFile(name) }
        guard size <= limit else { throw SceneBundleError.fileTooLarge(name) }
        do {
            return try Data(contentsOf: url, options: .mappedIfSafe)
        } catch {
            throw SceneBundleError.missingFile(name)
        }
    }

    static func decodeJSON<T: Decodable>(at url: URL, name: String) throws -> T {
        let data = try readFile(url, name: name, limit: maxJSONBytes)
        do {
            return try JSONDecoder().decode(T.self, from: data)
        } catch {
            throw SceneBundleError.decodeFailed(file: name, reason: String(describing: error))
        }
    }
}

// MARK: - Writing

public enum SceneBundleWriter {
    /// Writes manifest, timeline, track (+ binary), IMU and turns JSON.
    /// USDZ assets and video are not written.
    @discardableResult
    public static func write(_ bundle: OutboardSceneBundle, to dir: URL, binaryTrack: Bool = true) throws -> URL {
        let fm = FileManager.default
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var manifest = bundle.manifest
        manifest.assets.somaRigUSDZ = nil
        manifest.assets.terrainPlinthUSDZ = nil
        let assets = manifest.assets

        let timelineDoc = FrameTimelineDocument(ptsSeconds: bundle.timeline.ptsSeconds, sourceState: bundle.timeline.sourceState)
        try encoder.encode(timelineDoc).write(to: dir.appendingPathComponent(assets.timeline))

        let track = bundle.track
        let packed = track.packBinary()
        let binName = (assets.somaTrack as NSString).deletingPathExtension + ".bin"
        var inline: [String: FlatFloatArray]?
        if !binaryTrack {
            inline = [
                "root_translation_m": FlatFloatArray(track.rootTranslation),
                "root_rotation_quat_xyzw": FlatFloatArray(track.rootRotation),
                "joint_rotations_quat_xyzw": FlatFloatArray(track.jointRotations),
                "joint_occlusion_prob": FlatFloatArray(track.jointOcclusion),
                "com_world_m": FlatFloatArray(track.comWorld)
            ]
        }
        let trackDoc = SomaTrackDocument(
            provenance: track.provenance,
            model: bundle.isSynthetic ? SyntheticDemoBundleFactory.modelName : nil,
            jointNames: track.jointNames,
            parentIndices: track.parentIndices,
            frameCount: track.frameCount,
            binaryFile: binaryTrack ? binName : nil,
            layout: packed.layout,
            usdJointPaths: track.usdJointPaths,
            restOffsetsM: track.restOffsetsAreApproximate ? nil : track.restOffsets.map { [$0.x, $0.y, $0.z] },
            inline: inline,
            frameStates: track.frameStates,
            placement: bundle.placement
        )
        if binaryTrack {
            try packed.data.write(to: dir.appendingPathComponent(binName))
        }
        try encoder.encode(trackDoc).write(to: dir.appendingPathComponent(assets.somaTrack))
        try encoder.encode(bundle.imu).write(to: dir.appendingPathComponent(assets.imuG25))
        try encoder.encode(bundle.turns).write(to: dir.appendingPathComponent(assets.turns))
        try encoder.encode(manifest).write(to: dir.appendingPathComponent("manifest.json"))
        return dir
    }
}

// MARK: - Path safety

public enum PathSafety {
    /// Resolves a bundle-relative path. Refuses absolute paths, `..`
    /// components, backslashes, NUL, empty strings, and anything whose
    /// symlink-resolved location falls outside `root`.
    public static func resolve(_ relative: String, in root: URL) throws -> URL {
        guard isSafeRelativePath(relative) else { throw SceneBundleError.unsafePath(relative) }
        let rootResolved = root.standardizedFileURL.resolvingSymlinksInPath()
        let candidate = rootResolved.appendingPathComponent(relative).standardizedFileURL.resolvingSymlinksInPath()
        guard isContained(candidate, in: rootResolved) else { throw SceneBundleError.unsafePath(relative) }
        return candidate
    }

    /// The video is the one asset the reference exporter may link from outside
    /// the bundle, to avoid copying large clips. The name must still be a
    /// plain bundle-relative path, its parent must stay inside the bundle,
    /// and the link must end at a regular file. Returns nil if any check fails.
    public static func resolveVideo(_ relative: String, in root: URL) throws -> URL? {
        guard isSafeRelativePath(relative) else { throw SceneBundleError.unsafePath(relative) }
        let fm = FileManager.default
        let rootResolved = root.standardizedFileURL.resolvingSymlinksInPath()
        let lexical = rootResolved.appendingPathComponent(relative).standardizedFileURL
        let parent = lexical.deletingLastPathComponent().resolvingSymlinksInPath()
        guard parent == rootResolved || isContained(parent, in: rootResolved) else { throw SceneBundleError.unsafePath(relative) }
        let leaf = parent.appendingPathComponent(lexical.lastPathComponent)
        let target = leaf.resolvingSymlinksInPath()
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: target.path, isDirectory: &isDir), !isDir.boolValue,
              let type = (try? fm.attributesOfItem(atPath: target.path))?[.type] as? FileAttributeType,
              type == .typeRegular
        else { return nil }
        return target
    }

    public static func isSafeRelativePath(_ path: String) -> Bool {
        guard !path.isEmpty, path.utf8.count <= 1024 else { return false }
        guard !path.hasPrefix("/"), !path.hasPrefix("~"), !path.contains("\\"), !path.contains("\0") else { return false }
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        return parts.allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }

    public static func isContained(_ url: URL, in root: URL) -> Bool {
        let r = root.path.hasSuffix("/") ? root.path : root.path + "/"
        return url.path.hasPrefix(r)
    }

    /// A single safe file name: no separators, not `.` or `..`, limited charset.
    public static func isSafeFileName(_ name: String) -> Bool {
        guard !name.isEmpty, name.count <= 255, name != ".", name != ".." else { return false }
        return name.unicodeScalars.allSatisfy {
            CharacterSet.alphanumerics.contains($0) && $0.isASCII || "._-".unicodeScalars.contains($0)
        }
    }
}

// MARK: - Archives

public enum BundleArchive {
    public static let maxEntries = 10_000
    public static let maxTotalBytes: UInt64 = 4 * 1024 * 1024 * 1024

    /// Unpacks `outboard_scene.zip`. The archive is read and checked first:
    /// local entries must tile the file from byte 0 up to the central
    /// directory and match it, so self-extracting or prefixed zips are
    /// refused. Entries must be stored or deflated, and each deflate stream
    /// must end at its listed size and inflate to its listed size. No
    /// absolute or `..` names, no symlinks, no zip64 or encryption, and entry
    /// and size caps. Only then does `ditto` run. `destination` must not exist yet. The extracted
    /// tree is checked again afterwards. Returns the directory that holds
    /// manifest.json.
    public static func extract(zip: URL, to destination: URL) throws -> URL {
        let fm = FileManager.default
        guard !fm.fileExists(atPath: destination.path) else {
            throw SceneBundleError.archive("destination already exists")
        }
        try ZipDirectory.check(zip, maxEntries: maxEntries, maxTotalBytes: maxTotalBytes)
        try fm.createDirectory(at: destination, withIntermediateDirectories: true)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        process.arguments = ["-x", "-k", "--noqtn", zip.path, destination.path]
        // stderr goes to a file: a pipe read only after exit can fill and stall ditto.
        let errURL = fm.temporaryDirectory.appendingPathComponent("turnpro-ditto-\(UUID().uuidString).log")
        guard fm.createFile(atPath: errURL.path, contents: nil), let errHandle = try? FileHandle(forWritingTo: errURL) else {
            throw SceneBundleError.archive("could not create a log file for ditto")
        }
        defer {
            try? errHandle.close()
            try? fm.removeItem(at: errURL)
        }
        process.standardError = errHandle
        process.standardOutput = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            throw SceneBundleError.archive("ditto did not start")
        }
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            let head = (try? FileHandle(forReadingFrom: errURL)).flatMap { h -> Data? in
                defer { try? h.close() }
                return try? h.read(upToCount: 2048)
            } ?? Data()
            let msg = String(decoding: head, as: UTF8.self)
            throw SceneBundleError.archive(msg.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        try verifyTree(destination)
        return try findBundleRoot(in: destination)
    }

    static func verifyTree(_ root: URL) throws {
        let rootResolved = root.standardizedFileURL.resolvingSymlinksInPath()
        guard let walker = FileManager.default.enumerator(
            at: rootResolved,
            includingPropertiesForKeys: [.isSymbolicLinkKey, .fileSizeKey],
            options: []
        ) else { return }
        var total: UInt64 = 0
        for case let url as URL in walker {
            let values = try url.resourceValues(forKeys: [.isSymbolicLinkKey, .fileSizeKey])
            if values.isSymbolicLink == true {
                throw SceneBundleError.unsafePath(url.lastPathComponent)
            }
            guard PathSafety.isContained(url.standardizedFileURL, in: rootResolved) else {
                throw SceneBundleError.unsafePath(url.lastPathComponent)
            }
            total += UInt64(max(values.fileSize ?? 0, 0))
            guard total <= maxTotalBytes else { throw SceneBundleError.archive("archive unpacks to more than the studio accepts") }
        }
    }

    /// manifest.json at the top, or inside exactly one subdirectory.
    public static func findBundleRoot(in dir: URL) throws -> URL {
        let fm = FileManager.default
        if fm.fileExists(atPath: dir.appendingPathComponent("manifest.json").path) { return dir }
        let children = (try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isDirectoryKey]))?
            .filter { !$0.lastPathComponent.hasPrefix(".") && !$0.lastPathComponent.hasPrefix("__MACOSX") } ?? []
        let dirs = children.filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
        if dirs.count == 1, fm.fileExists(atPath: dirs[0].appendingPathComponent("manifest.json").path) {
            return dirs[0]
        }
        throw SceneBundleError.missingFile("manifest.json")
    }
}

/// Reads a zip's central directory without extracting anything.
public enum ZipDirectory {
    public struct Entry: Sendable, Equatable {
        public var name: String
        public var uncompressedSize: UInt64
        public var isSymlink: Bool
    }

    /// `maxEntries` and `maxTotalBytes` are enforced on the listed counts and
    /// sizes before any entry is inflated.
    public static func entries(_ data: Data, maxEntries: Int = .max, maxTotalBytes: UInt64 = .max) throws -> [Entry] {
        func u16(_ o: Int) -> Int { Int(data[data.startIndex + o]) | Int(data[data.startIndex + o + 1]) << 8 }
        func u32(_ o: Int) -> UInt32 {
            UInt32(data[data.startIndex + o]) | UInt32(data[data.startIndex + o + 1]) << 8
                | UInt32(data[data.startIndex + o + 2]) << 16 | UInt32(data[data.startIndex + o + 3]) << 24
        }
        let bad = SceneBundleError.archive("not a readable zip archive")
        guard data.count >= 22 else { throw bad }
        // End-of-central-directory record: last 22 bytes plus up to 64 KiB of comment.
        var eocd = -1
        var o = data.count - 22
        let floor = max(0, data.count - 22 - 0xFFFF)
        while o >= floor {
            if u32(o) == 0x0605_4b50 { eocd = o; break }
            o -= 1
        }
        guard eocd >= 0 else { throw bad }
        let count = u16(eocd + 10)
        let size = Int(u32(eocd + 12))
        let offset = Int(u32(eocd + 16))
        guard count != 0xFFFF, size != 0xFFFF_FFFF, offset != 0xFFFF_FFFF else {
            throw SceneBundleError.archive("zip64 archives are not supported")
        }
        guard offset >= 0, size >= 0, offset + size <= eocd else { throw bad }
        guard count <= maxEntries else { throw SceneBundleError.archive("archive has too many entries") }
        var listedTotal: UInt64 = 0
        var entries: [Entry] = []
        var spans: [(start: Int, end: Int)] = []
        var p = offset
        for _ in 0..<count {
            guard p + 46 <= offset + size, u32(p) == 0x0201_4b50 else { throw bad }
            let flags = u16(p + 8)
            guard flags & 0x1 == 0 else { throw SceneBundleError.archive("encrypted archives are not supported") }
            let method = u16(p + 10)
            guard method == 0 || method == 8 else {
                throw SceneBundleError.archive("only stored and deflated zip entries are supported")
            }
            let crc = u32(p + 16)
            let compressed = Int(u32(p + 20))
            let uncompressed = u32(p + 24)
            let nameLen = u16(p + 28)
            let extraLen = u16(p + 30)
            let commentLen = u16(p + 32)
            let external = u32(p + 38)
            let localOffset = Int(u32(p + 42))
            guard p + 46 + nameLen <= offset + size else { throw bad }
            guard uncompressed != 0xFFFF_FFFF, localOffset != 0xFFFF_FFFF else {
                throw SceneBundleError.archive("zip64 archives are not supported")
            }
            let nameData = data.subdata(in: (data.startIndex + p + 46)..<(data.startIndex + p + 46 + nameLen))
            guard let name = String(data: nameData, encoding: .utf8) else { throw bad }
            // Extractors may go by the local header instead of the central
            // directory, so the two must name the same file.
            guard localOffset + 30 <= offset, u32(localOffset) == 0x0403_4b50 else { throw bad }
            let localNameLen = u16(localOffset + 26)
            let localExtraLen = u16(localOffset + 28)
            guard localOffset + 30 + localNameLen <= offset else { throw bad }
            let localName = data.subdata(in: (data.startIndex + localOffset + 30)..<(data.startIndex + localOffset + 30 + localNameLen))
            guard localName == nameData else {
                throw SceneBundleError.archive("local and central names differ for \(name)")
            }
            guard u16(localOffset + 6) == flags, u16(localOffset + 8) == method else {
                throw SceneBundleError.archive("local and central headers differ for \(name)")
            }
            listedTotal += UInt64(uncompressed)
            guard listedTotal <= maxTotalBytes else {
                throw SceneBundleError.archive("archive unpacks to more than the studio accepts")
            }
            // Sizes in the local header are zero when a data descriptor follows (flag bit 3).
            if flags & 0x8 == 0, u32(localOffset + 18) != UInt32(compressed) || u32(localOffset + 22) != uncompressed {
                throw SceneBundleError.archive("local and central sizes differ for \(name)")
            }
            let dataStart = localOffset + 30 + localNameLen + localExtraLen
            var end = dataStart + compressed
            guard end <= offset else { throw bad }
            if method == 0 {
                guard UInt32(compressed) == uncompressed else {
                    throw SceneBundleError.archive("stored entry \(name) has mismatched sizes")
                }
            } else {
                // ditto ends a deflated entry where its deflate stream ends and
                // writes whatever the stream inflates to. The stream must end
                // exactly at the listed size and inflate to the listed size, or
                // a hidden entry or a zip bomb could ride inside it.
                let raw = data[(data.startIndex + dataStart)..<(data.startIndex + end)]
                guard inflatedSize(raw, limit: UInt64(uncompressed)) == UInt64(uncompressed) else {
                    throw SceneBundleError.archive("deflated entry \(name) does not match its listed sizes")
                }
            }
            if flags & 0x8 != 0 {
                // Data descriptor. The signature is optional in the spec, but
                // ditto cannot find the next entry without it, so require it
                // (ditto and Python both write it) and require it to agree
                // with the central directory.
                guard end + 16 <= offset, u32(end) == 0x0807_4b50, u32(end + 4) == crc,
                      u32(end + 8) == UInt32(compressed), u32(end + 12) == uncompressed else {
                    throw SceneBundleError.archive("data descriptor for \(name) does not match the directory")
                }
                end += 16
            }
            spans.append((localOffset, end))
            // Unix (3) and OS X (19) hosts store the file mode in the high 16
            // bits; other hosts leave them zero. Check the bits whatever the host.
            let mode = (external >> 16) & 0o170000
            entries.append(Entry(name: name, uncompressedSize: UInt64(uncompressed), isSymlink: mode == 0o120000))
            p += 46 + nameLen + extraLen + commentLen
        }
        // Extractors such as ditto walk local headers in file order, so every
        // byte before the central directory must belong to a listed entry.
        // Otherwise an unlisted entry could slip past the name and size checks.
        var cursor = 0
        for span in spans.sorted(by: { $0.start < $1.start }) {
            guard span.start == cursor else {
                throw SceneBundleError.archive("archive holds data the directory does not list")
            }
            cursor = span.end
        }
        guard cursor == offset else { throw SceneBundleError.archive("archive holds data the directory does not list") }
        return entries
    }

    /// Inflates raw deflate data without keeping the output. Returns the
    /// output size, or nil when the stream is broken, ends before the last
    /// input byte, or inflates past `limit`. Uses zlib because it reports
    /// exactly how much input the stream used.
    static func inflatedSize(_ raw: Data, limit: UInt64) -> UInt64? {
        // Even an empty file deflates to at least two bytes, so no bytes
        // means a broken entry. Common writers store empty files instead.
        guard !raw.isEmpty, raw.count <= Int(UInt32.max) else { return nil }
        var stream = z_stream()
        // -15: raw deflate, no zlib header, as zip stores it.
        guard inflateInit2_(&stream, -15, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size)) == Z_OK else { return nil }
        defer { inflateEnd(&stream) }
        let chunk = 64 * 1024
        let out = UnsafeMutablePointer<UInt8>.allocate(capacity: chunk)
        defer { out.deallocate() }
        return raw.withUnsafeBytes { (src: UnsafeRawBufferPointer) -> UInt64? in
            guard let base = src.bindMemory(to: UInt8.self).baseAddress else { return nil }
            stream.next_in = UnsafeMutablePointer(mutating: base)
            stream.avail_in = uInt(src.count)
            var total: UInt64 = 0
            while true {
                stream.next_out = out
                stream.avail_out = uInt(chunk)
                let status = inflate(&stream, Z_NO_FLUSH)
                total += UInt64(chunk - Int(stream.avail_out))
                if total > limit { return nil }
                switch status {
                case Z_STREAM_END:
                    return stream.avail_in == 0 ? total : nil
                case Z_OK:
                    // All input is supplied up front, so a pass that fills no
                    // output and leaves input means the data stops mid-stream.
                    if stream.avail_out != 0 && stream.avail_in == 0 { return nil }
                default:
                    return nil
                }
            }
        }
    }

    /// Throws unless every entry is a plain relative file or directory and
    /// the archive fits the caps.
    public static func check(_ zip: URL, maxEntries: Int, maxTotalBytes: UInt64) throws {
        let attrs = try? FileManager.default.attributesOfItem(atPath: zip.path)
        guard let fileSize = attrs?[.size] as? Int else { throw SceneBundleError.missingFile(zip.lastPathComponent) }
        guard UInt64(fileSize) <= maxTotalBytes else { throw SceneBundleError.fileTooLarge(zip.lastPathComponent) }
        let data: Data
        do {
            data = try Data(contentsOf: zip, options: .mappedIfSafe)
        } catch {
            throw SceneBundleError.missingFile(zip.lastPathComponent)
        }
        let list = try entries(data, maxEntries: maxEntries, maxTotalBytes: maxTotalBytes)
        for e in list {
            if e.isSymlink { throw SceneBundleError.unsafePath(e.name) }
            let trimmed = e.name.hasSuffix("/") ? String(e.name.dropLast()) : e.name
            guard PathSafety.isSafeRelativePath(trimmed) else { throw SceneBundleError.unsafePath(e.name) }
        }
    }
}
