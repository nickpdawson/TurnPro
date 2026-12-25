import Foundation

// Codable models for the files inside an `outboard_scene/1.0` bundle.
// The manifest matches `schema/outboard_scene_1_0.schema.json`. The other
// files follow the reference exporter; fields the studio does not need are
// optional so newer exporters can add keys without breaking older viewers.

// MARK: - Manifest

public struct ManifestProvenance: Codable, Sendable, Equatable {
    public var imu: ProvenanceState
    public var lidar: ProvenanceState
    public var pose3D: ProvenanceState
    public var turns: ProvenanceState
    public var coaching: ProvenanceState
    public var perSkiForce: ProvenanceState

    enum CodingKeys: String, CodingKey, CaseIterable {
        case imu
        case lidar
        case pose3D = "pose_3d"
        case turns
        case coaching
        case perSkiForce = "per_ski_force"
    }

    /// Wire keys, in schema order.
    public static var wireKeys: [String] { CodingKeys.allCases.map(\.rawValue) }

    public init(
        imu: ProvenanceState,
        lidar: ProvenanceState,
        pose3D: ProvenanceState,
        turns: ProvenanceState,
        coaching: ProvenanceState,
        perSkiForce: ProvenanceState
    ) {
        self.imu = imu
        self.lidar = lidar
        self.pose3D = pose3D
        self.turns = turns
        self.coaching = coaching
        self.perSkiForce = perSkiForce
    }

    /// Field-by-field weakest of two summaries. Used to fold a sub-file's own
    /// claim into the manifest claim without ever raising either.
    public func weakest(with other: ManifestProvenance) -> ManifestProvenance {
        ManifestProvenance(
            imu: .weakest(imu, other.imu),
            lidar: .weakest(lidar, other.lidar),
            pose3D: .weakest(pose3D, other.pose3D),
            turns: .weakest(turns, other.turns),
            coaching: .weakest(coaching, other.coaching),
            perSkiForce: .weakest(perSkiForce, other.perSkiForce)
        )
    }
}

public struct ManifestAssets: Codable, Sendable, Equatable {
    public var timeline: String
    public var somaRigUSDZ: String?
    public var somaTrack: String
    public var imuG25: String
    public var terrainPlinthUSDZ: String?
    public var turns: String

    enum CodingKeys: String, CodingKey, CaseIterable {
        case timeline
        case somaRigUSDZ = "soma_rig_usdz"
        case somaTrack = "soma_track"
        case imuG25 = "imu_g25"
        case terrainPlinthUSDZ = "terrain_plinth_usdz"
        case turns
    }

    public static var requiredWireKeys: [String] { ["timeline", "soma_track", "imu_g25", "turns"] }
    public static var wireKeys: [String] { CodingKeys.allCases.map(\.rawValue) }

    public init(
        timeline: String = "frame_timeline.json",
        somaRigUSDZ: String? = nil,
        somaTrack: String = "soma_track_77j.json",
        imuG25: String = "imu_g25.json",
        terrainPlinthUSDZ: String? = nil,
        turns: String = "turns.json"
    ) {
        self.timeline = timeline
        self.somaRigUSDZ = somaRigUSDZ
        self.somaTrack = somaTrack
        self.imuG25 = imuG25
        self.terrainPlinthUSDZ = terrainPlinthUSDZ
        self.turns = turns
    }

    /// Every path the manifest names, for path-safety checks.
    public var allPaths: [String] {
        [timeline, somaTrack, imuG25, turns] + [somaRigUSDZ, terrainPlinthUSDZ].compactMap { $0 }
    }
}

public struct OutboardSceneManifest: Codable, Sendable, Equatable {
    public static let schemaVersion = "outboard_scene/1.0"

    public var schemaVersion: String
    public var clipID: String
    public var videoFilename: String?
    public var fpsNominal: Double
    public var durationS: Double
    public var pipelineVersion: String?
    public var provenance: ManifestProvenance
    public var assets: ManifestAssets

    enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case clipID = "clip_id"
        case videoFilename = "video_filename"
        case fpsNominal = "fps_nominal"
        case durationS = "duration_s"
        case pipelineVersion = "pipeline_version"
        case provenance
        case assets
    }

    public static var requiredWireKeys: [String] {
        ["schema_version", "clip_id", "fps_nominal", "duration_s", "provenance", "assets"]
    }
    public static var wireKeys: [String] { CodingKeys.allCases.map(\.rawValue) }

    public init(
        clipID: String,
        videoFilename: String?,
        fpsNominal: Double,
        durationS: Double,
        pipelineVersion: String? = nil,
        provenance: ManifestProvenance,
        assets: ManifestAssets = ManifestAssets()
    ) {
        self.schemaVersion = Self.schemaVersion
        self.clipID = clipID
        self.videoFilename = videoFilename
        self.fpsNominal = fpsNominal
        self.durationS = durationS
        self.pipelineVersion = pipelineVersion
        self.provenance = provenance
        self.assets = assets
    }

    /// Schema rules the Codable shape cannot express on its own.
    public func validate() throws {
        guard schemaVersion == Self.schemaVersion else {
            throw SceneBundleError.unsupportedSchema(schemaVersion)
        }
        guard !clipID.isEmpty else { throw SceneBundleError.invalidManifest("clip_id is empty") }
        guard fpsNominal.isFinite, fpsNominal > 0 else {
            throw SceneBundleError.invalidManifest("fps_nominal must be > 0")
        }
        guard durationS.isFinite, durationS > 0 else {
            throw SceneBundleError.invalidManifest("duration_s must be > 0")
        }
    }
}

// MARK: - frame_timeline/1.0

public struct FrameTimelineDocument: Codable, Sendable, Equatable {
    public static let schemaVersion = "frame_timeline/1.0"

    public var schemaVersion: String
    public var frameCount: Int
    public var ptsSeconds: [Double]
    public var sourceState: ProvenanceState

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case frameCount = "frame_count"
        case ptsSeconds = "pts_seconds"
        case sourceState = "source_state"
    }

    public init(ptsSeconds: [Double], sourceState: ProvenanceState) {
        self.schemaVersion = Self.schemaVersion
        self.frameCount = ptsSeconds.count
        self.ptsSeconds = ptsSeconds
        self.sourceState = sourceState
    }
}

// MARK: - turns.json

public enum TurnDirection: String, Codable, Sendable, Equatable {
    case left = "L"
    case right = "R"

    public var opposite: TurnDirection { self == .left ? .right : .left }
}

public enum TurnPhase: String, CaseIterable, Sendable, Equatable {
    case transition
    case apex
    case finish

    public var title: String {
        switch self {
        case .transition: "Transition"
        case .apex: "Apex"
        case .finish: "Finish"
        }
    }
}

public struct TurnEvent: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var dir: TurnDirection?
    public var outside: String?
    public var startS: Double
    public var endS: Double
    public var apexS: Double
    public var peakG: Double?
    public var floorG: Double?
    public var lidarMeanPitchDeg: Double?
    public var lidarCamberDeg: Double?
    public var speedMph: Double?
    public var note: String?

    enum CodingKeys: String, CodingKey {
        case id, dir, outside, note
        case startS = "start_s"
        case endS = "end_s"
        case apexS = "apex_s"
        case peakG = "peak_g"
        case floorG = "floor_g"
        case lidarMeanPitchDeg = "lidar_mean_pitch_deg"
        case lidarCamberDeg = "lidar_camber_deg"
        case speedMph = "speed_mph"
    }

    public init(
        id: String,
        dir: TurnDirection?,
        outside: String? = nil,
        startS: Double,
        endS: Double,
        apexS: Double,
        peakG: Double? = nil,
        floorG: Double? = nil,
        lidarMeanPitchDeg: Double? = nil,
        lidarCamberDeg: Double? = nil,
        speedMph: Double? = nil,
        note: String? = nil
    ) {
        self.id = id
        self.dir = dir
        self.outside = outside
        self.startS = startS
        self.endS = endS
        self.apexS = apexS
        self.peakG = peakG
        self.floorG = floorG
        self.lidarMeanPitchDeg = lidarMeanPitchDeg
        self.lidarCamberDeg = lidarCamberDeg
        self.speedMph = speedMph
        self.note = note
    }

    public var durationS: Double { max(0, endS - startS) }

    public func contains(_ seconds: Double) -> Bool { seconds >= startS && seconds < endS }

    /// Jump target for a turn pill. Finish is the middle of the apex-to-end
    /// span, so it lands inside this turn rather than on the next transition.
    public func timestamp(for phase: TurnPhase) -> Double {
        switch phase {
        case .transition: startS
        case .apex: apexS
        case .finish: apexS + (endS - apexS) * 0.5
        }
    }

    func validate() throws {
        guard startS.isFinite, endS.isFinite, apexS.isFinite, startS < endS, startS <= apexS, apexS <= endS else {
            throw SceneBundleError.invalidTurns("\(id): needs start_s <= apex_s <= end_s and start_s < end_s")
        }
        if let peakG, let floorG, floorG > peakG {
            throw SceneBundleError.invalidTurns("\(id): floor_g above peak_g")
        }
    }
}

public struct TurnsDocument: Codable, Sendable, Equatable {
    public var provenance: ProvenanceState
    public var noteProvenance: ProvenanceState?
    public var turns: [TurnEvent]

    enum CodingKeys: String, CodingKey {
        case provenance, turns
        case noteProvenance = "note_provenance"
    }

    public init(provenance: ProvenanceState, noteProvenance: ProvenanceState? = .interpreted, turns: [TurnEvent]) {
        self.provenance = provenance
        self.noteProvenance = noteProvenance
        self.turns = turns
    }
}

// MARK: - imu_g25.json

public struct IMUTimeAlignment: Codable, Sendable, Equatable {
    public var state: ProvenanceState
    public var note: String?

    public init(state: ProvenanceState, note: String? = nil) {
        self.state = state
        self.note = note
    }
}

public struct IMUG25Document: Codable, Sendable, Equatable {
    public var provenance: ProvenanceState
    public var sampleRateHz: Double?
    public var timeS: [Double]
    public var g25: [Double]
    public var rollDeg: [Double]?
    public var pitchDeg: [Double]?
    public var timeAlignment: IMUTimeAlignment?

    enum CodingKeys: String, CodingKey {
        case provenance, g25
        case sampleRateHz = "sample_rate_hz"
        case timeS = "time_s"
        case rollDeg = "roll_deg"
        case pitchDeg = "pitch_deg"
        case timeAlignment = "time_alignment"
    }

    public init(
        provenance: ProvenanceState,
        sampleRateHz: Double?,
        timeS: [Double],
        g25: [Double],
        rollDeg: [Double]? = nil,
        pitchDeg: [Double]? = nil,
        timeAlignment: IMUTimeAlignment? = nil
    ) {
        self.provenance = provenance
        self.sampleRateHz = sampleRateHz
        self.timeS = timeS
        self.g25 = g25
        self.rollDeg = rollDeg
        self.pitchDeg = pitchDeg
        self.timeAlignment = timeAlignment
    }

    func validate() throws {
        guard timeS.count == g25.count else {
            throw SceneBundleError.invalidIMU("time_s and g25 differ in length")
        }
        if let rollDeg, rollDeg.count != timeS.count { throw SceneBundleError.invalidIMU("roll_deg length") }
        if let pitchDeg, pitchDeg.count != timeS.count { throw SceneBundleError.invalidIMU("pitch_deg length") }
        for i in timeS.indices {
            guard timeS[i].isFinite, g25[i].isFinite else {
                throw SceneBundleError.invalidIMU("non-finite sample at \(i)")
            }
            if i > 0 && timeS[i] <= timeS[i - 1] {
                throw SceneBundleError.invalidIMU("time_s not strictly increasing at \(i)")
            }
        }
    }

    /// Linear interpolation of g25 at `seconds`, O(log N). Nil outside the
    /// recorded span, so the strip shows a gap instead of an invented value.
    public func g25(at seconds: Double) -> Double? {
        guard let first = timeS.first, let last = timeS.last, seconds.isFinite,
              seconds >= first, seconds <= last else { return nil }
        var low = 0
        var high = timeS.count - 1
        while low + 1 < high {
            let mid = (low + high) >> 1
            if timeS[mid] <= seconds { low = mid } else { high = mid }
        }
        if high == low { return g25[low] }
        let span = timeS[high] - timeS[low]
        let alpha = span > 0 ? (seconds - timeS[low]) / span : 0
        return g25[low] + (g25[high] - g25[low]) * alpha
    }
}

// MARK: - soma_track_77j.json

public struct TensorSlice: Codable, Sendable, Equatable {
    public var offset: Int
    public var shape: [Int]
    public var dtype: String

    public init(offset: Int, shape: [Int], dtype: String = "float32") {
        self.offset = offset
        self.shape = shape
        self.dtype = dtype
    }

    /// Element count, or nil if any dimension is negative or the product overflows.
    public var elementCount: Int? {
        var total = 1
        for d in shape {
            guard d >= 0 else { return nil }
            let (product, overflow) = total.multipliedReportingOverflow(by: d)
            guard !overflow else { return nil }
            total = product
        }
        return total
    }
}

public struct SomaTrackDocument: Codable, Sendable, Equatable {
    public static let schemaVersion = "soma_track_77j/1.0"
    public static let arrayNames = [
        "root_translation_m",
        "root_rotation_quat_xyzw",
        "joint_rotations_quat_xyzw",
        "joint_occlusion_prob",
        "com_world_m"
    ]

    public var schemaVersion: String
    public var provenance: ProvenanceState
    public var model: String?
    public var jointNames: [String]
    public var parentIndices: [Int]
    public var frameCount: Int
    public var binaryFile: String?
    public var layout: [String: TensorSlice]
    public var usdJointPaths: [String]?
    /// Additive, optional: rest offset of each joint from its parent in metres.
    /// Lets a viewer draw a stick figure when no rig USDZ is present.
    public var restOffsetsM: [[Float]]?
    /// Inline arrays, keyed like `layout`, used when `binary_file` is null.
    public var inline: [String: FlatFloatArray]?
    /// Per-frame pose state. `unavailable` frames hold placeholder values and
    /// must not be drawn.
    public var frameStates: [ProvenanceState]?
    /// How the exporter placed the skier on the terrain. Only the per-frame
    /// slope pitch is read.
    public var placement: SomaPlacement?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case provenance, model, layout, inline, placement
        case frameStates = "frame_states"
        case jointNames = "joint_names"
        case parentIndices = "parent_indices"
        case frameCount = "frame_count"
        case binaryFile = "binary_file"
        case usdJointPaths = "usd_joint_paths"
        case restOffsetsM = "rest_offsets_m"
    }

    public init(
        provenance: ProvenanceState,
        model: String?,
        jointNames: [String],
        parentIndices: [Int],
        frameCount: Int,
        binaryFile: String?,
        layout: [String: TensorSlice],
        usdJointPaths: [String]? = nil,
        restOffsetsM: [[Float]]? = nil,
        inline: [String: FlatFloatArray]? = nil,
        frameStates: [ProvenanceState]? = nil,
        placement: SomaPlacement? = nil
    ) {
        self.schemaVersion = Self.schemaVersion
        self.provenance = provenance
        self.model = model
        self.jointNames = jointNames
        self.parentIndices = parentIndices
        self.frameCount = frameCount
        self.binaryFile = binaryFile
        self.layout = layout
        self.usdJointPaths = usdJointPaths
        self.restOffsetsM = restOffsetsM
        self.inline = inline
        self.frameStates = frameStates
        self.placement = placement
    }
}

public struct SomaPlacement: Codable, Sendable, Equatable {
    /// Downhill slope pitch under the skier at each frame, degrees. Null
    /// entries mean no LiDAR sample there.
    public var slopePitchDeg: [Double?]?
    public var lidarSource: String?

    enum CodingKeys: String, CodingKey {
        case slopePitchDeg = "slope_pitch_deg"
        case lidarSource = "lidar_source"
    }

    public init(slopePitchDeg: [Double?]?, lidarSource: String? = nil) {
        self.slopePitchDeg = slopePitchDeg
        self.lidarSource = lidarSource
    }
}

/// A nested JSON number array of any depth, flattened in row-major order on decode.
public struct FlatFloatArray: Codable, Sendable, Equatable {
    public var values: [Float]

    public init(_ values: [Float]) { self.values = values }

    public init(from decoder: Decoder) throws {
        var out: [Float] = []
        try Self.flatten(decoder: decoder, into: &out, depth: 0)
        values = out
    }

    private static func flatten(decoder: Decoder, into out: inout [Float], depth: Int) throws {
        guard depth < 8 else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "array nested too deep"))
        }
        if let single = try? decoder.singleValueContainer(), let v = try? single.decode(Float.self) {
            out.append(v)
            return
        }
        var container = try decoder.unkeyedContainer()
        while !container.isAtEnd {
            let nested = try container.superDecoder()
            try flatten(decoder: nested, into: &out, depth: depth + 1)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(values)
    }
}
