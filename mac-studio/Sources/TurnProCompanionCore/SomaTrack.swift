import Foundation
import simd

public enum SomaTrackError: Error, Equatable, Sendable {
    case unsupportedSchema(String)
    case invalidHierarchy(String)
    case missingArray(String)
    case badShape(name: String, expected: [Int], actual: [Int])
    case badDType(name: String, dtype: String)
    case outOfBounds(name: String)
    case nonFinite(name: String)
    case badQuaternion(name: String, index: Int)
    case badFrameStates(String)
    case noData
}

/// Where the bone lengths used for forward kinematics came from.
public enum RestOffsetSource: String, Sendable, Equatable {
    /// `rest_offsets_m` in the track file.
    case bundle
    /// The rig USDZ's rest transforms.
    case rig
    /// Guessed from joint names. Good enough to draw; not good enough to measure.
    case guessed
}

/// One sampled instant of a track: the pose, or nil when the frame must not
/// be drawn, plus the state that applies to it.
public struct PoseSample: Sendable, Equatable {
    public var pose: SkeletonPose?
    public var state: ProvenanceState

    public init(pose: SkeletonPose?, state: ProvenanceState) {
        self.pose = state == .unavailable ? nil : pose
        self.state = state
    }
}

/// A decoded, validated joint track. Arrays are flat, row-major float32.
public struct SomaTrack: Sendable, Equatable {
    public let jointNames: [String]
    public let parentIndices: [Int]
    public let frameCount: Int
    public let rootTranslation: [Float]      // N * 3
    public let rootRotation: [Float]         // N * 4, xyzw
    public let jointRotations: [Float]       // N * J * 4, xyzw, parent-relative (index 0 = root)
    public let jointOcclusion: [Float]       // N * J
    public let comWorld: [Float]             // N * 3
    public let restOffsets: [SIMD3<Float>]   // J, metres in parent frame
    public let restSource: RestOffsetSource
    public let provenance: ProvenanceState
    /// Per-frame states from the exporter, already capped at `provenance`.
    /// Nil when the file has none.
    public let frameStates: [ProvenanceState]?
    public let usdJointPaths: [String]?

    public var jointCount: Int { jointNames.count }
    public var restOffsetsAreApproximate: Bool { restSource == .guessed }

    /// State of one frame: the weaker of the track claim and the frame's own.
    public func frameState(_ index: Int) -> ProvenanceState {
        guard let frameStates else { return provenance }
        return .weakest(provenance, frameStates[min(max(index, 0), frameCount - 1)])
    }

    /// Frames that may be drawn and measured.
    public func isDrawable(_ index: Int) -> Bool { frameState(index) != .unavailable }

    /// Ceiling for readouts built from joint positions. Guessed bone lengths
    /// put errors the size of the reading itself into hip, shoulder and foot
    /// positions, so those readouts are an interpretation at best.
    public var metricCeiling: ProvenanceState { restSource == .guessed ? .interpreted : .measured }

    public init(
        jointNames: [String],
        parentIndices: [Int],
        frameCount: Int,
        rootTranslation: [Float],
        rootRotation: [Float],
        jointRotations: [Float],
        jointOcclusion: [Float],
        comWorld: [Float],
        restOffsets: [SIMD3<Float>]?,
        restSource: RestOffsetSource? = nil,
        provenance: ProvenanceState,
        frameStates: [ProvenanceState]? = nil,
        usdJointPaths: [String]? = nil
    ) throws {
        try Self.validateHierarchy(names: jointNames, parents: parentIndices)
        let n = frameCount
        let j = jointNames.count
        guard n > 0 else { throw SomaTrackError.noData }
        let expected: [(String, [Float], Int)] = [
            ("root_translation_m", rootTranslation, n * 3),
            ("root_rotation_quat_xyzw", rootRotation, n * 4),
            ("joint_rotations_quat_xyzw", jointRotations, n * j * 4),
            ("joint_occlusion_prob", jointOcclusion, n * j),
            ("com_world_m", comWorld, n * 3)
        ]
        for (name, values, count) in expected {
            guard values.count == count else {
                throw SomaTrackError.badShape(name: name, expected: [count], actual: [values.count])
            }
            guard values.allSatisfy(\.isFinite) else { throw SomaTrackError.nonFinite(name: name) }
        }
        if let restOffsets, restOffsets.count != j || !restOffsets.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) {
            throw SomaTrackError.badShape(name: "rest_offsets_m", expected: [j, 3], actual: [restOffsets.count, 3])
        }
        if let frameStates, frameStates.count != n {
            throw SomaTrackError.badFrameStates("frame_states has \(frameStates.count) entries for \(n) frames")
        }
        if let usdJointPaths, usdJointPaths.count != j {
            throw SomaTrackError.invalidHierarchy("usd_joint_paths and joint_names differ in length")
        }
        self.jointNames = jointNames
        self.parentIndices = parentIndices
        self.frameCount = n
        self.rootTranslation = rootTranslation
        self.rootRotation = try Self.normalizedQuaternions(rootRotation, name: "root_rotation_quat_xyzw")
        self.jointRotations = try Self.normalizedQuaternions(jointRotations, name: "joint_rotations_quat_xyzw")
        self.jointOcclusion = jointOcclusion.map { min(max($0, 0), 1) }
        self.comWorld = comWorld
        self.restOffsets = restOffsets ?? RestOffsetHeuristic.offsets(for: jointNames, parents: parentIndices)
        self.restSource = restOffsets == nil ? .guessed : (restSource ?? .bundle)
        self.provenance = provenance
        // A frame can never claim more than the track as a whole.
        self.frameStates = frameStates?.map { .weakest($0, provenance) }
        self.usdJointPaths = usdJointPaths
    }

    /// The same track with bone lengths taken from the rig's rest transforms.
    /// `rigTranslations` maps a joint name or USD joint path to its rest
    /// translation in the parent frame. Returns nil unless every non-root
    /// joint is covered, so a partial match never mixes real and guessed bones.
    public func withRigRestOffsets(_ rigTranslations: [String: SIMD3<Float>]) -> SomaTrack? {
        var byLeaf: [String: SIMD3<Float>] = [:]
        for (key, value) in rigTranslations {
            byLeaf[String(key.split(separator: "/").last ?? Substring(key))] = value
        }
        var offsets = [SIMD3<Float>](repeating: .zero, count: jointCount)
        for k in 1..<max(jointCount, 1) {
            let path = usdJointPaths?[k]
            guard let v = path.flatMap({ rigTranslations[$0] }) ?? rigTranslations[jointNames[k]] ?? byLeaf[jointNames[k]],
                  v.x.isFinite, v.y.isFinite, v.z.isFinite
            else { return nil }
            offsets[k] = v
        }
        return try? SomaTrack(
            jointNames: jointNames,
            parentIndices: parentIndices,
            frameCount: frameCount,
            rootTranslation: rootTranslation,
            rootRotation: rootRotation,
            jointRotations: jointRotations,
            jointOcclusion: jointOcclusion,
            comWorld: comWorld,
            restOffsets: offsets,
            restSource: .rig,
            provenance: provenance,
            frameStates: frameStates,
            usdJointPaths: usdJointPaths
        )
    }

    static func validateHierarchy(names: [String], parents: [Int]) throws {
        guard !names.isEmpty else { throw SomaTrackError.invalidHierarchy("no joints") }
        guard names.count == parents.count else {
            throw SomaTrackError.invalidHierarchy("joint_names and parent_indices differ in length")
        }
        guard Set(names).count == names.count else { throw SomaTrackError.invalidHierarchy("duplicate joint names") }
        guard parents[0] == -1 else { throw SomaTrackError.invalidHierarchy("joint 0 must be the root") }
        for i in 1..<parents.count where !(0..<i).contains(parents[i]) {
            throw SomaTrackError.invalidHierarchy("parent of joint \(i) must come before it")
        }
    }

    /// Rejects zero or wildly non-unit quaternions; renormalises small drift.
    static func normalizedQuaternions(_ values: [Float], name: String) throws -> [Float] {
        var out = values
        var i = 0
        while i < out.count {
            let q = SIMD4<Float>(out[i], out[i + 1], out[i + 2], out[i + 3])
            let len = simd_length(q)
            guard len > 0.5, len < 1.5 else { throw SomaTrackError.badQuaternion(name: name, index: i / 4) }
            let u = q / len
            out[i] = u.x; out[i + 1] = u.y; out[i + 2] = u.z; out[i + 3] = u.w
            i += 4
        }
        return out
    }

    // MARK: Decoding

    /// Decodes from the track document plus the binary file when the document
    /// names one. All offsets are bounds-checked against the binary length.
    public static func decode(document doc: SomaTrackDocument, binary: Data?) throws -> SomaTrack {
        guard doc.schemaVersion == SomaTrackDocument.schemaVersion else {
            throw SomaTrackError.unsupportedSchema(doc.schemaVersion)
        }
        try validateHierarchy(names: doc.jointNames, parents: doc.parentIndices)
        let n = doc.frameCount
        let j = doc.jointNames.count
        guard n > 0 else { throw SomaTrackError.noData }
        let shapes: [String: [Int]] = [
            "root_translation_m": [n, 3],
            "root_rotation_quat_xyzw": [n, 4],
            "joint_rotations_quat_xyzw": [n, j, 4],
            "joint_occlusion_prob": [n, j],
            "com_world_m": [n, 3]
        ]
        var arrays: [String: [Float]] = [:]
        for name in SomaTrackDocument.arrayNames {
            let shape = shapes[name]!
            guard let slice = doc.layout[name] else { throw SomaTrackError.missingArray(name) }
            guard slice.shape == shape else { throw SomaTrackError.badShape(name: name, expected: shape, actual: slice.shape) }
            guard slice.dtype == "float32" else { throw SomaTrackError.badDType(name: name, dtype: slice.dtype) }
            guard let count = slice.elementCount else { throw SomaTrackError.outOfBounds(name: name) }
            if doc.binaryFile != nil {
                guard let binary else { throw SomaTrackError.noData }
                arrays[name] = try readFloat32LE(binary, offset: slice.offset, count: count, name: name)
            } else {
                guard let values = doc.inline?[name]?.values else { throw SomaTrackError.missingArray(name) }
                guard values.count == count else {
                    throw SomaTrackError.badShape(name: name, expected: shape, actual: [values.count])
                }
                arrays[name] = values
            }
        }
        var states: [ProvenanceState]?
        if let fs = doc.frameStates {
            guard fs.count == n else {
                throw SomaTrackError.badFrameStates("frame_states has \(fs.count) entries for \(n) frames")
            }
            states = fs
        }
        var rest: [SIMD3<Float>]?
        if let offsets = doc.restOffsetsM {
            guard offsets.count == j, offsets.allSatisfy({ $0.count == 3 && $0.allSatisfy(\.isFinite) }) else {
                throw SomaTrackError.badShape(name: "rest_offsets_m", expected: [j, 3], actual: [offsets.count])
            }
            rest = offsets.map { SIMD3<Float>($0[0], $0[1], $0[2]) }
        }
        return try SomaTrack(
            jointNames: doc.jointNames,
            parentIndices: doc.parentIndices,
            frameCount: n,
            rootTranslation: arrays["root_translation_m"]!,
            rootRotation: arrays["root_rotation_quat_xyzw"]!,
            jointRotations: arrays["joint_rotations_quat_xyzw"]!,
            jointOcclusion: arrays["joint_occlusion_prob"]!,
            comWorld: arrays["com_world_m"]!,
            restOffsets: rest,
            provenance: doc.provenance,
            frameStates: states,
            usdJointPaths: doc.usdJointPaths
        )
    }

    static func readFloat32LE(_ data: Data, offset: Int, count: Int, name: String) throws -> [Float] {
        let (bytes, overflow) = count.multipliedReportingOverflow(by: 4)
        guard !overflow, offset >= 0 else { throw SomaTrackError.outOfBounds(name: name) }
        let (end, overflow2) = offset.addingReportingOverflow(bytes)
        guard !overflow2, end <= data.count else { throw SomaTrackError.outOfBounds(name: name) }
        var out = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: offset)
            for i in 0..<count {
                let bits = base.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)
                out[i] = Float(bitPattern: UInt32(littleEndian: bits))
            }
        }
        return out
    }

    /// Packs the arrays as float32 little-endian in the reference exporter's
    /// order and returns the matching layout.
    public func packBinary() -> (data: Data, layout: [String: TensorSlice]) {
        let n = frameCount
        let j = jointCount
        let ordered: [(String, [Float], [Int])] = [
            ("root_translation_m", rootTranslation, [n, 3]),
            ("root_rotation_quat_xyzw", rootRotation, [n, 4]),
            ("joint_rotations_quat_xyzw", jointRotations, [n, j, 4]),
            ("joint_occlusion_prob", jointOcclusion, [n, j]),
            ("com_world_m", comWorld, [n, 3])
        ]
        var data = Data()
        var layout: [String: TensorSlice] = [:]
        for (name, values, shape) in ordered {
            layout[name] = TensorSlice(offset: data.count, shape: shape)
            for v in values {
                withUnsafeBytes(of: v.bitPattern.littleEndian) { data.append(contentsOf: $0) }
            }
        }
        return (data, layout)
    }

    // MARK: Sampling

    func quat(_ array: [Float], at index: Int) -> simd_quatf {
        let b = index * 4
        return simd_quatf(ix: array[b], iy: array[b + 1], iz: array[b + 2], r: array[b + 3])
    }

    func vec3(_ array: [Float], at index: Int) -> SIMD3<Float> {
        let b = index * 3
        return SIMD3<Float>(array[b], array[b + 1], array[b + 2])
    }

    public func rootPosition(frame: Int) -> SIMD3<Float> {
        vec3(rootTranslation, at: min(max(frame, 0), frameCount - 1))
    }

    /// Root positions of drawable frames only. Placeholder frames would bend
    /// the trajectory, travel direction and fall line.
    public var drawableRootPositions: [SIMD3<Float>] {
        (0..<frameCount).filter(isDrawable).map { rootPosition(frame: $0) }
    }

    /// Samples the track at `seconds`. Paused views ask for the exact frame;
    /// playback asks for a slerp between the bracketing frames, whose state
    /// is the weaker of the two. Unavailable frames come back with no pose.
    public func sample(timeline: FrameTimeline, at seconds: Double, interpolate: Bool) -> PoseSample {
        if interpolate && timeline.frameCount == frameCount {
            let s = timeline.interpolation(at: seconds)
            let state = s.alpha > 0 ? ProvenanceState.weakest(frameState(s.lower), frameState(s.upper)) : frameState(s.lower)
            guard state != .unavailable else { return PoseSample(pose: nil, state: .unavailable) }
            return PoseSample(pose: pose(lower: s.lower, upper: s.upper, alpha: s.alpha), state: state)
        }
        let frame = min(timeline.frameIndex(at: seconds), frameCount - 1)
        let state = frameState(frame)
        guard state != .unavailable else { return PoseSample(pose: nil, state: .unavailable) }
        return PoseSample(pose: pose(lower: frame), state: state)
    }

    /// Forward kinematics for one frame, or a slerp between two frames.
    public func pose(lower: Int, upper: Int? = nil, alpha: Float = 0) -> SkeletonPose {
        let a = min(max(lower, 0), frameCount - 1)
        var b = min(max(upper ?? a, 0), frameCount - 1)
        let t = (b == a) ? 0 : min(max(alpha, 0), 1)
        // Alpha 0 is the exact stored frame, not a slerp that drifts by an ulp.
        if t == 0 { b = a }
        let j = jointCount
        var positions = [SIMD3<Float>](repeating: .zero, count: j)
        var rotations = [simd_quatf](repeating: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), count: j)
        let rootPos = simd_mix(vec3(rootTranslation, at: a), vec3(rootTranslation, at: b), SIMD3(repeating: t))
        let rootRot = simd_slerp(quat(rootRotation, at: a), quat(rootRotation, at: b), t)
        positions[0] = rootPos
        rotations[0] = rootRot
        var occlusion = [Float](repeating: 0, count: j)
        occlusion[0] = jointOcclusion[a * j] * (1 - t) + jointOcclusion[b * j] * t
        for k in 1..<max(j, 1) {
            let p = parentIndices[k]
            let local = simd_slerp(quat(jointRotations, at: a * j + k), quat(jointRotations, at: b * j + k), t)
            rotations[k] = simd_normalize(rotations[p] * local)
            positions[k] = positions[p] + rotations[p].act(restOffsets[k])
            occlusion[k] = jointOcclusion[a * j + k] * (1 - t) + jointOcclusion[b * j + k] * t
        }
        let com = simd_mix(vec3(comWorld, at: a), vec3(comWorld, at: b), SIMD3(repeating: t))
        return SkeletonPose(positions: positions, rotations: rotations, occlusion: occlusion, com: com)
    }
}

/// World-space joint positions and rotations for one instant.
public struct SkeletonPose: Sendable, Equatable {
    public var positions: [SIMD3<Float>]
    public var rotations: [simd_quatf]
    public var occlusion: [Float]
    public var com: SIMD3<Float>

    public init(positions: [SIMD3<Float>], rotations: [simd_quatf], occlusion: [Float], com: SIMD3<Float>) {
        self.positions = positions
        self.rotations = rotations
        self.occlusion = occlusion
        self.com = com
    }

    public func translated(by offset: SIMD3<Float>) -> SkeletonPose {
        SkeletonPose(positions: positions.map { $0 + offset }, rotations: rotations, occlusion: occlusion, com: com + offset)
    }
}

/// Approximate rest offsets from joint names, for drawing a stick figure until
/// real bone lengths are known. Readouts built on them are capped at
/// interpreted (`SomaTrack.metricCeiling`).
public enum RestOffsetHeuristic {
    public static func offsets(for names: [String], parents: [Int]? = nil) -> [SIMD3<Float>] {
        names.enumerated().map { index, name in
            guard index > 0 else { return .zero }
            // A sided joint hanging straight off the root is a hip, whatever it
            // is called (SOMA names it LeftLeg, Mixamo LeftUpLeg).
            if let parents, parents[index] == 0, let side = side(of: name) {
                return SIMD3(0.09 * side, -0.07, 0)
            }
            return offset(for: name)
        }
    }

    static func side(of raw: String) -> Float? {
        let key = JointRoles.normalize(raw)
        if key.hasPrefix("left") { return 1 }
        if key.hasPrefix("right") { return -1 }
        if key.hasPrefix("l") && JointRoles.sidedBases.contains(String(key.dropFirst())) { return 1 }
        if key.hasPrefix("r") && JointRoles.sidedBases.contains(String(key.dropFirst())) { return -1 }
        return nil
    }

    static func offset(for raw: String) -> SIMD3<Float> {
        let key = JointRoles.normalize(raw)
        let side: Float
        let base: String
        if key.hasPrefix("left") { side = 1; base = String(key.dropFirst(4)) }
        else if key.hasPrefix("right") { side = -1; base = String(key.dropFirst(5)) }
        else if key.hasPrefix("l") && JointRoles.sidedBases.contains(String(key.dropFirst())) { side = 1; base = String(key.dropFirst()) }
        else if key.hasPrefix("r") && JointRoles.sidedBases.contains(String(key.dropFirst())) { side = -1; base = String(key.dropFirst()) }
        else { side = 0; base = key }
        switch base {
        case "upleg", "hip", "thigh": return SIMD3(0.09 * side, -0.07, 0)
        case "leg", "knee", "shin": return SIMD3(0, -0.42, 0)
        case "foot", "ankle": return SIMD3(0, -0.41, 0)
        case "toebase", "toe", "toes": return SIMD3(0, -0.06, 0.12)
        case "shoulder", "clavicle": return SIMD3(0.07 * side, 0.12, 0)
        case "arm", "upperarm": return SIMD3(0.10 * side, 0, 0)
        case "forearm", "elbow": return SIMD3(0, -0.27, 0)
        case "hand", "wrist": return SIMD3(0, -0.25, 0)
        case "neck": return SIMD3(0, 0.12, 0)
        case "head": return SIMD3(0, 0.10, 0)
        default:
            if base.hasPrefix("spine") || base.hasPrefix("chest") { return SIMD3(0, 0.12, 0) }
            return SIMD3(0, 0.02, 0)
        }
    }
}

/// Finds the joints the coaching math needs, across common naming styles
/// (`LeftUpLeg`, `left_hip`, `l_hip`, ...).
public struct JointRoles: Sendable, Equatable {
    public var leftHip: Int
    public var rightHip: Int
    public var leftShoulder: Int
    public var rightShoulder: Int
    public var leftFoot: Int
    public var rightFoot: Int

    static let sidedBases: Set<String> = [
        "hip", "knee", "ankle", "foot", "toe", "shoulder", "elbow", "wrist", "hand", "clavicle", "thigh", "shin"
    ]

    static func normalize(_ name: String) -> String {
        let leaf = name.split(separator: "/").last.map(String.init) ?? name
        return leaf.lowercased().filter { $0.isLetter || $0.isNumber }
    }

    /// Hips are found by walking up from each foot to the joint that hangs
    /// off the root, because the same name means different joints across rigs
    /// (`LeftLeg` is the hip in SOMA and the knee in Mixamo).
    public init?(jointNames: [String], parentIndices: [Int]? = nil) {
        let keys = jointNames.map(Self.normalize)
        func find(_ candidates: [String]) -> Int? {
            for c in candidates { if let i = keys.firstIndex(of: c) { return i } }
            return nil
        }
        func hip(above foot: Int) -> Int? {
            guard let parents = parentIndices, parents.count == jointNames.count else { return nil }
            var j = foot
            var guardCount = 0
            while j > 0, parents[j] > 0, guardCount < parents.count {
                j = parents[j]
                guardCount += 1
            }
            return j > 0 && parents[j] == 0 && j != foot ? j : nil
        }
        guard
            let lf = find(["leftfoot", "leftankle", "lankle", "lfoot"]),
            let rf = find(["rightfoot", "rightankle", "rankle", "rfoot"]),
            let lh = hip(above: lf) ?? find(["leftupleg", "lefthip", "lhip", "leftthigh"]),
            let rh = hip(above: rf) ?? find(["rightupleg", "righthip", "rhip", "rightthigh"]),
            let ls = find(["leftarm", "leftshoulder", "lshoulder", "leftupperarm"]),
            let rs = find(["rightarm", "rightshoulder", "rshoulder", "rightupperarm"])
        else { return nil }
        leftHip = lh; rightHip = rh; leftShoulder = ls; rightShoulder = rs; leftFoot = lf; rightFoot = rf
    }

    /// Index of each joint's left/right counterpart (itself when unsided).
    public static func mirrorMap(for jointNames: [String]) -> [Int] {
        var index: [String: Int] = [:]
        for (i, n) in jointNames.enumerated() { index[n] = i }
        return jointNames.enumerated().map { i, name in
            guard let swapped = swapSide(name), let j = index[swapped] else { return i }
            return j
        }
    }

    static func swapSide(_ name: String) -> String? {
        let pairs: [(String, String)] = [
            ("Left", "Right"), ("left", "right"), ("LEFT", "RIGHT"), ("l_", "r_"), ("L_", "R_")
        ]
        for (a, b) in pairs {
            if name.hasPrefix(a) { return b + name.dropFirst(a.count) }
            if name.hasPrefix(b) { return a + name.dropFirst(b.count) }
            if let r = name.range(of: "_" + a) { return name.replacingCharacters(in: r, with: "_" + b) }
            if let r = name.range(of: "_" + b) { return name.replacingCharacters(in: r, with: "_" + a) }
        }
        return nil
    }
}

extension JointRoles {
    public init?(track: SomaTrack) {
        self.init(jointNames: track.jointNames, parentIndices: track.parentIndices)
    }
}

extension SomaTrack {
    /// Parent-relative rotation of `joint`, slerped between two frames.
    public func localRotation(joint: Int, lower: Int, upper: Int, alpha: Float) -> simd_quatf {
        let a = min(max(lower, 0), frameCount - 1)
        let b = min(max(upper, 0), frameCount - 1)
        let qa = quat(jointRotations, at: a * jointCount + joint)
        guard alpha > 0, b != a else { return qa }
        return simd_slerp(qa, quat(jointRotations, at: b * jointCount + joint), min(alpha, 1))
    }
}
