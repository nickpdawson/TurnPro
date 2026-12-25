import Foundation
import simd

/// Scene frame used across the bundle: right-handed, Y up, metres.
public enum SceneAxes {
    public static let up = SIMD3<Float>(0, 1, 0)
}

// MARK: - Overhead separation

/// Upper-body vs lower-body separation, read from above: both axes are
/// projected onto the horizontal plane, not the slope plane.
public struct SeparationReading: Sendable, Equatable {
    /// Hip axis yaw relative to the ski lateral axis, degrees, CCW about the plane normal.
    public var hipCounterRotationDeg: Float
    /// Shoulder axis yaw relative to the ski lateral axis.
    public var shoulderYawDeg: Float
    /// Shoulders minus hips, wrapped to (-180, 180].
    public var separationDeg: Float
}

public enum SeparationMath {
    /// Signed angle from `a` to `b` about `normal`, degrees, after projecting
    /// both onto the plane perpendicular to `normal`. Nil when either axis is
    /// (nearly) parallel to the normal.
    public static func signedAngleDeg(from a: SIMD3<Float>, to b: SIMD3<Float>, about normal: SIMD3<Float>) -> Float? {
        let n = simd_normalize(normal)
        let pa = a - simd_dot(a, n) * n
        let pb = b - simd_dot(b, n) * n
        guard simd_length(pa) > 1e-5, simd_length(pb) > 1e-5 else { return nil }
        let ua = simd_normalize(pa)
        let ub = simd_normalize(pb)
        let angle = atan2(simd_dot(simd_cross(ua, ub), n), simd_dot(ua, ub))
        return angle * 180 / .pi
    }

    public static func wrapDeg(_ deg: Float) -> Float {
        var d = deg.truncatingRemainder(dividingBy: 360)
        if d <= -180 { d += 360 }
        if d > 180 { d -= 360 }
        return d
    }

    /// Hip and shoulder axes point from the right joint to the left joint.
    /// The ski lateral axis is `normal x travel`, which also points to the
    /// skier's left, so a square stance reads 0 degrees.
    public static func reading(
        pose: SkeletonPose,
        roles: JointRoles,
        travel: SIMD3<Float>,
        planeNormal: SIMD3<Float> = SceneAxes.up
    ) -> SeparationReading? {
        let hipAxis = pose.positions[roles.leftHip] - pose.positions[roles.rightHip]
        let shoulderAxis = pose.positions[roles.leftShoulder] - pose.positions[roles.rightShoulder]
        let lateral = simd_cross(planeNormal, travel)
        guard simd_length(lateral) > 1e-5,
              let hip = signedAngleDeg(from: lateral, to: hipAxis, about: planeNormal),
              let shoulder = signedAngleDeg(from: lateral, to: shoulderAxis, about: planeNormal)
        else { return nil }
        return SeparationReading(
            hipCounterRotationDeg: hip,
            shoulderYawDeg: shoulder,
            separationDeg: wrapDeg(shoulder - hip)
        )
    }
}

// MARK: - Side-on fore/aft

public enum ForeAftMath {
    /// Centre of mass ahead of (+) or behind (-) the mid-foot point, measured
    /// along the travel direction pitched into the slope. Metres.
    public static func offsetM(
        pose: SkeletonPose,
        roles: JointRoles,
        travel: SIMD3<Float>,
        slopePitchDeg: Float
    ) -> Float? {
        let flat = SIMD3<Float>(travel.x, 0, travel.z)
        guard simd_length(flat) > 1e-5 else { return nil }
        let f = simd_normalize(flat)
        let pitch = slopePitchDeg * .pi / 180
        // Positive pitch means travel points downhill, so the slope tangent dips below horizontal.
        let tangent = simd_normalize(f * cos(pitch) - SceneAxes.up * sin(pitch))
        let mid = (pose.positions[roles.leftFoot] + pose.positions[roles.rightFoot]) * 0.5
        return simd_dot(pose.com - mid, tangent)
    }
}

// MARK: - Travel direction

public enum TrackKinematics {
    /// Horizontal unit travel direction at `frame` from a central difference
    /// of root positions over +/- `halfWindow` frames. Placeholder frames are
    /// skipped: the window shrinks toward `frame` until both ends are drawable.
    public static func travelDirection(track: SomaTrack, frame: Int, halfWindow: Int = 3) -> SIMD3<Float> {
        let f = min(max(frame, 0), track.frameCount - 1)
        var lo = max(f - halfWindow, 0)
        var hi = min(f + halfWindow, track.frameCount - 1)
        while lo < f && !track.isDrawable(lo) { lo += 1 }
        while hi > f && !track.isDrawable(hi) { hi -= 1 }
        let a = track.rootPosition(frame: lo)
        let b = track.rootPosition(frame: hi)
        var d = b - a
        d.y = 0
        if simd_length(d) < 1e-4 { return fallLine(track: track) }
        return simd_normalize(d)
    }

    /// Horizontal direction from the first to the last drawable root position.
    public static func fallLine(track: SomaTrack) -> SIMD3<Float> {
        let drawable = (0..<track.frameCount).filter(track.isDrawable)
        guard let first = drawable.first, let last = drawable.last, last > first else { return SIMD3<Float>(0, 0, 1) }
        var d = track.rootPosition(frame: last) - track.rootPosition(frame: first)
        d.y = 0
        return simd_length(d) < 1e-4 ? SIMD3<Float>(0, 0, 1) : simd_normalize(d)
    }
}

// MARK: - Mirrored strong-vs-weak comparison

/// A vertical plane containing the fall line. Reflecting across it turns a
/// left turn into a right turn.
public struct MirrorPlane: Sendable, Equatable {
    public var point: SIMD3<Float>
    public var normal: SIMD3<Float>

    public init(point: SIMD3<Float>, normal: SIMD3<Float>) {
        self.point = point
        self.normal = simd_normalize(normal)
    }

    /// Plane through `point` containing `fallLine` and world up.
    public init(point: SIMD3<Float>, fallLine: SIMD3<Float>) {
        let flat = SIMD3<Float>(fallLine.x, 0, fallLine.z)
        let f = simd_length(flat) > 1e-5 ? simd_normalize(flat) : SIMD3<Float>(0, 0, 1)
        self.init(point: point, normal: simd_cross(SceneAxes.up, f))
    }

    public func reflect(_ p: SIMD3<Float>) -> SIMD3<Float> {
        p - 2 * simd_dot(p - point, normal) * normal
    }

    /// Conjugating a rotation by a reflection keeps it proper: axis reflects,
    /// angle flips sign. For q = (v, w) that is (-(M v), w).
    public func reflect(_ q: simd_quatf) -> simd_quatf {
        let v = q.imag
        let mv = v - 2 * simd_dot(v, normal) * normal
        return simd_quatf(real: q.real, imag: -mv)
    }
}

public struct TurnPair: Sendable, Equatable {
    public var strong: TurnEvent
    public var weak: TurnEvent
}

public enum MirroredTurnComparator {
    /// Strongest turn by peak g, paired with the weakest turn of the other
    /// direction. Nil when turns lack direction or peak g.
    public static func suggestPair(_ turns: [TurnEvent]) -> TurnPair? {
        let rated = turns.filter { $0.dir != nil && $0.peakG != nil }
        guard let strong = rated.max(by: { $0.peakG! < $1.peakG! }) else { return nil }
        let others = rated.filter { $0.dir == strong.dir?.opposite }
        guard let weak = others.min(by: { $0.peakG! < $1.peakG! }) else { return nil }
        return TurnPair(strong: strong, weak: weak)
    }

    /// Maps a time in `from` onto `to` piecewise-linearly through start, apex
    /// and end, so apex meets apex even when the turns differ in length.
    public static func phaseLockedTime(_ t: Double, from: TurnEvent, to: TurnEvent) -> Double {
        let clamped = min(max(t, from.startS), from.endS)
        if clamped <= from.apexS {
            let span = from.apexS - from.startS
            let u = span > 0 ? (clamped - from.startS) / span : 1
            return to.startS + u * (to.apexS - to.startS)
        }
        let span = from.endS - from.apexS
        let u = span > 0 ? (clamped - from.apexS) / span : 1
        return to.apexS + u * (to.endS - to.apexS)
    }

    /// Mirrors a pose across `plane`, swapping left and right joints so the
    /// mirrored figure keeps correct limb labels.
    public static func mirror(_ pose: SkeletonPose, across plane: MirrorPlane, mirrorMap: [Int]) -> SkeletonPose {
        precondition(mirrorMap.count == pose.positions.count)
        var positions = pose.positions
        var rotations = pose.rotations
        var occlusion = pose.occlusion
        for j in positions.indices {
            let src = mirrorMap[j]
            positions[j] = plane.reflect(pose.positions[src])
            rotations[j] = plane.reflect(pose.rotations[src])
            occlusion[j] = pose.occlusion[src]
        }
        return SkeletonPose(positions: positions, rotations: rotations, occlusion: occlusion, com: plane.reflect(pose.com))
    }

    /// Offset that puts the ghost's root on the live skier's root, so the two
    /// figures overlay in place.
    public static func overlayOffset(live: SkeletonPose, ghost: SkeletonPose) -> SIMD3<Float> {
        live.positions[0] - ghost.positions[0]
    }

    /// The ghost is geometry derived from the pose track inside turn bounds,
    /// so it can be no stronger than either. Picking which turn is "strong"
    /// is a judgement, so the comparison is at most interpreted.
    public static func ghostProvenance(pose3D: ProvenanceState, turns: ProvenanceState) -> ProvenanceState {
        .weakest(.weakest(pose3D, turns), .interpreted)
    }
}

/// The optional third comparison lane.
public enum ReferenceLaneKind: Sendable, Equatable {
    case simulatedTarget
    /// A recorded human reference. Carries its source pose provenance.
    case referenceClip(source: ProvenanceState)

    public var badge: String {
        switch self {
        case .simulatedTarget: "SIMULATED TARGET"
        case .referenceClip: "REFERENCE CLIP"
        }
    }

    /// Simulated targets are `simulated`. A reference clip is at best
    /// `estimated` and never stronger than its own source.
    public var provenance: ProvenanceState {
        switch self {
        case .simulatedTarget: .simulated
        case .referenceClip(let source): .weakest(source, .estimated)
        }
    }

    /// State of a reference clip whose pose and turns both matter, because
    /// the lane locks onto the clip's turns.
    public static func referenceClip(pose: ProvenanceState, turns: ProvenanceState) -> ReferenceLaneKind {
        .referenceClip(source: .weakest(pose, turns))
    }
}

// MARK: - Slope profile and curve sampling

/// LiDAR slope pitch as a step profile over the timeline.
public struct SlopeProfile: Sendable, Equatable {
    public struct Step: Sendable, Equatable {
        public var startS: Double
        public var endS: Double
        public var pitchDeg: Double
    }

    public enum Source: Sendable, Equatable {
        /// Per-frame pitch under the skier (`placement.slope_pitch_deg`).
        case perFrame
        /// One mean pitch per turn (`lidar_mean_pitch_deg`).
        case perTurn
        case none
    }

    public var steps: [Step]
    public var provenance: ProvenanceState
    public var source: Source

    /// Per-turn means. The spans are the turn bounds, so the profile is no
    /// stronger than the turns either.
    public init(turns: [TurnEvent], lidar: ProvenanceState, turnsState: ProvenanceState) {
        steps = turns.compactMap { t in
            guard let p = t.lidarMeanPitchDeg, p.isFinite else { return nil }
            return Step(startS: t.startS, endS: t.endS, pitchDeg: p)
        }.sorted { $0.startS < $1.startS }
        provenance = steps.isEmpty ? .unavailable : .weakest(lidar, turnsState)
        source = steps.isEmpty ? .none : .perTurn
    }

    /// Per-frame pitch sampled along the skier's path. The path comes from
    /// the pose, so the profile is no stronger than the pose. Frames the track
    /// cannot draw get no pitch.
    public init(perFrame pitches: [Double?], timeline: FrameTimeline, track: SomaTrack, lidar: ProvenanceState) {
        var out: [Step] = []
        if pitches.count == timeline.frameCount {
            for i in 0..<pitches.count {
                guard let p = pitches[i], p.isFinite, track.isDrawable(i) else { continue }
                let start = timeline.ptsSeconds[i]
                let end = i + 1 < timeline.frameCount ? timeline.ptsSeconds[i + 1] : timeline.endSeconds
                out.append(Step(startS: start, endS: end, pitchDeg: p))
            }
        }
        steps = out
        provenance = out.isEmpty ? .unavailable : .weakest(lidar, track.provenance)
        source = out.isEmpty ? .none : .perFrame
    }

    public func pitchDeg(at seconds: Double) -> Double? {
        guard provenance != .unavailable, seconds.isFinite else { return nil }
        var low = 0
        var high = steps.count
        while low < high {
            let mid = (low + high) >> 1
            if steps[mid].startS <= seconds { low = mid + 1 } else { high = mid }
        }
        guard low > 0 else { return nil }
        let step = steps[low - 1]
        return seconds < step.endS ? step.pitchDeg : nil
    }
}

public struct CurveBucket: Sendable, Equatable {
    public var startS: Double
    public var endS: Double
    public var min: Double
    public var max: Double
}

public enum CurveSampler {
    /// Min/max per time bucket so a dense 100 Hz curve draws at any width
    /// without dropping peaks. Empty buckets are omitted (shown as gaps).
    public static func minMaxBuckets(time: [Double], values: [Double], start: Double, end: Double, buckets: Int) -> [CurveBucket] {
        guard buckets > 0, end > start, time.count == values.count, !time.isEmpty else { return [] }
        let width = (end - start) / Double(buckets)
        var out: [CurveBucket] = []
        out.reserveCapacity(buckets)
        var i = lowerBound(time, start)
        for b in 0..<buckets {
            let b0 = start + Double(b) * width
            let b1 = b == buckets - 1 ? end : b0 + width
            var lo = Double.infinity
            var hi = -Double.infinity
            let isLast = b == buckets - 1
            while i < time.count && (time[i] < b1 || (isLast && time[i] <= end)) {
                lo = Swift.min(lo, values[i])
                hi = Swift.max(hi, values[i])
                i += 1
            }
            if lo <= hi { out.append(CurveBucket(startS: b0, endS: b1, min: lo, max: hi)) }
        }
        return out
    }

    static func lowerBound(_ a: [Double], _ x: Double) -> Int {
        var low = 0
        var high = a.count
        while low < high {
            let mid = (low + high) >> 1
            if a[mid] < x { low = mid + 1 } else { high = mid }
        }
        return low
    }
}
