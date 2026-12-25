import Foundation
import simd
import Testing
@testable import TurnProCompanionCore

@Suite("Mirrored comparison, separation and camera math")
struct CoachingMathTests {
    let demo = SyntheticDemoBundleFactory.make()

    func turn(_ id: String, _ dir: TurnDirection?, _ s: Double, _ a: Double, _ e: Double, peak: Double?) -> TurnEvent {
        TurnEvent(id: id, dir: dir, startS: s, endS: e, apexS: a, peakG: peak, floorG: peak.map { $0 - 0.5 })
    }

    @Test func reflectionIsAnIsometricInvolution() {
        let plane = MirrorPlane(point: SIMD3(1, 2, 3), fallLine: SIMD3(0.3, -0.5, 1))
        #expect(approx(simd_length(plane.normal), 1))
        #expect(approx(plane.normal.y, 0))
        let onPlane = plane.point + simd_normalize(SIMD3<Float>(0.3, 0, 1)) * 5 + SIMD3(0, 4, 0)
        #expect(simd_distance(plane.reflect(onPlane), onPlane) < 1e-4)
        let p = SIMD3<Float>(4, -1, 7)
        let q = SIMD3<Float>(-2, 3, 0.5)
        #expect(simd_distance(plane.reflect(plane.reflect(p)), p) < 1e-4)
        #expect(approx(simd_distance(plane.reflect(p), plane.reflect(q)), simd_distance(p, q)))
        // Points on either side swap sides.
        #expect(simd_dot(p - plane.point, plane.normal) * simd_dot(plane.reflect(p) - plane.point, plane.normal) <= 0)
    }

    @Test func quaternionReflectionMatchesMatrixConjugation() {
        let plane = MirrorPlane(point: .zero, normal: SIMD3(1, 0, 0.4))
        let n = plane.normal
        let m = matrix_identity_float3x3 - 2 * simd_float3x3(columns: (n * n.x, n * n.y, n * n.z))
        var rng = SplitMix(seed: 7)
        for _ in 0..<50 {
            let axis = simd_normalize(SIMD3<Float>(Float(rng.next() % 200) - 100, Float(rng.next() % 200) - 100, Float(rng.next() % 200) - 99))
            let q = simd_quatf(angle: Float(rng.next() % 628) / 100, axis: axis)
            let expected = m * simd_float3x3(q) * m
            let got = simd_float3x3(plane.reflect(q))
            for c in 0..<3 { #expect(simd_distance(expected[c], got[c]) < 1e-4) }
            #expect(simd_determinant(got) > 0.99)
        }
    }

    @Test func mirrorSwapsSidesAndFlipsSeparation() throws {
        let track = demo.bundle.track
        let roles = try #require(JointRoles(jointNames: track.jointNames))
        let map = JointRoles.mirrorMap(for: track.jointNames)
        #expect(map[roles.leftHip] == roles.rightHip && map[roles.rightHip] == roles.leftHip)
        #expect(map[0] == 0)
        #expect(map.sorted() == Array(0..<track.jointCount))
        let frame = demo.bundle.timeline.frameIndex(at: demo.bundle.turns.turns[0].apexS)
        let pose = track.pose(lower: frame)
        let travel = TrackKinematics.travelDirection(track: track, frame: frame)
        let fall = TrackKinematics.fallLine(track: track)
        let plane = MirrorPlane(point: pose.positions[0], fallLine: fall)
        let mirrored = MirroredTurnComparator.mirror(pose, across: plane, mirrorMap: map)
        let mirroredTravel = plane.reflect(travel + plane.point) - plane.point
        let a = try #require(SeparationMath.reading(pose: pose, roles: roles, travel: travel))
        let b = try #require(SeparationMath.reading(pose: mirrored, roles: roles, travel: mirroredTravel))
        #expect(approx(a.separationDeg, -b.separationDeg, 0.05))
        #expect(approx(a.hipCounterRotationDeg, -b.hipCounterRotationDeg, 0.05))
        // Root sits on the plane, so it stays put; the left hip lands where the reflected right hip was.
        #expect(simd_distance(mirrored.positions[0], pose.positions[0]) < 1e-4)
        #expect(simd_distance(mirrored.positions[roles.leftHip], plane.reflect(pose.positions[roles.rightHip])) < 1e-5)
        let offset = MirroredTurnComparator.overlayOffset(live: pose.translated(by: SIMD3(3, 0, 0)), ghost: mirrored)
        #expect(simd_distance(mirrored.translated(by: offset).positions[0], pose.positions[0] + SIMD3(3, 0, 0)) < 1e-4)
    }

    @Test func separationOfKnownPose() throws {
        // Hips square to the skis, shoulders turned 20 degrees about Y.
        let names = ["pelvis", "left_hip", "right_hip", "left_shoulder", "right_shoulder", "left_ankle", "right_ankle"]
        let roles = try #require(JointRoles(jointNames: names))
        let turn = simd_quatf(angle: 20 * .pi / 180, axis: SIMD3(0, 1, 0))
        let positions: [SIMD3<Float>] = [
            .zero, SIMD3(0.1, 0, 0), SIMD3(-0.1, 0, 0),
            turn.act(SIMD3(0.2, 0.5, 0)), turn.act(SIMD3(-0.2, 0.5, 0)),
            SIMD3(0.1, -0.9, 0), SIMD3(-0.1, -0.9, 0)
        ]
        let pose = SkeletonPose(positions: positions, rotations: Array(repeating: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), count: 7), occlusion: Array(repeating: 0, count: 7), com: SIMD3(0, 0.1, 0.05))
        let r = try #require(SeparationMath.reading(pose: pose, roles: roles, travel: SIMD3(0, 0, 1)))
        #expect(approx(r.hipCounterRotationDeg, 0, 1e-3))
        #expect(approx(abs(r.separationDeg), 20, 1e-2))
        #expect(approx(r.separationDeg, r.shoulderYawDeg - r.hipCounterRotationDeg, 1e-3))
        // Centre of mass 5 cm ahead of mid-foot on flat ground, travel +Z.
        let flat = try #require(ForeAftMath.offsetM(pose: pose, roles: roles, travel: SIMD3(0, 0, 1), slopePitchDeg: 0))
        #expect(approx(flat, 0.05, 1e-4))
        // On a 30 degree slope a com stacked vertically over the feet reads as behind.
        let pitched = try #require(ForeAftMath.offsetM(pose: pose, roles: roles, travel: SIMD3(0, 0, 1), slopePitchDeg: 30))
        #expect(pitched < flat)
        #expect(ForeAftMath.offsetM(pose: pose, roles: roles, travel: SIMD3(0, 1, 0), slopePitchDeg: 10) == nil)
        #expect(SeparationMath.wrapDeg(190) == -170)
        #expect(SeparationMath.wrapDeg(-180) == 180)
        #expect(SeparationMath.signedAngleDeg(from: SIMD3(0, 1, 0), to: SIMD3(1, 0, 0), about: SIMD3(0, 1, 0)) == nil)
    }

    @Test func phaseLockMapsLandmarks() {
        let weak = turn("T2", .left, 2.0, 2.6, 4.0, peak: 1.3)
        let strong = turn("T5", .right, 8.0, 9.2, 9.8, peak: 1.9)
        #expect(approx(MirroredTurnComparator.phaseLockedTime(2.0, from: weak, to: strong), 8.0))
        #expect(approx(MirroredTurnComparator.phaseLockedTime(2.6, from: weak, to: strong), 9.2))
        #expect(approx(MirroredTurnComparator.phaseLockedTime(4.0, from: weak, to: strong), 9.8))
        #expect(approx(MirroredTurnComparator.phaseLockedTime(2.3, from: weak, to: strong), 8.6))
        #expect(approx(MirroredTurnComparator.phaseLockedTime(1.0, from: weak, to: strong), 8.0))
        #expect(approx(MirroredTurnComparator.phaseLockedTime(9.0, from: weak, to: strong), 9.8))
        var last = -Double.infinity
        for t in stride(from: 1.5, through: 4.5, by: 0.01) {
            let m = MirroredTurnComparator.phaseLockedTime(t, from: weak, to: strong)
            #expect(m >= last)
            last = m
        }
        let degenerate = turn("D", .left, 1, 1, 2, peak: 1)
        #expect(approx(MirroredTurnComparator.phaseLockedTime(1, from: degenerate, to: strong), 9.2))
    }

    @Test func suggestPairPicksStrongestAndWeakestOpposite() throws {
        let turns = [
            turn("T1", .right, 0, 0.5, 1, peak: 1.5),
            turn("T2", .left, 1, 1.5, 2, peak: 1.2),
            turn("T3", .right, 2, 2.5, 3, peak: 2.1),
            turn("T4", .left, 3, 3.5, 4, peak: 1.4),
            turn("T5", nil, 4, 4.5, 5, peak: 3.0)
        ]
        let pair = try #require(MirroredTurnComparator.suggestPair(turns))
        #expect(pair.strong.id == "T3" && pair.weak.id == "T2")
        #expect(MirroredTurnComparator.suggestPair(turns.filter { $0.dir == .right }) == nil)
        #expect(MirroredTurnComparator.suggestPair([]) == nil)
    }

    @Test func turnPhaseTimestampsStayInsideTheTurn() {
        let t = turn("T1", .left, 1, 1.4, 2.2, peak: 1)
        #expect(t.timestamp(for: .transition) == 1)
        #expect(t.timestamp(for: .apex) == 1.4)
        #expect(approx(t.timestamp(for: .finish), 1.8))
        for p in TurnPhase.allCases { #expect(t.contains(t.timestamp(for: p))) }
    }

    @Test func cameraPresetsGeometry() {
        let focus = SIMD3<Float>(2, 5, -3)
        let travel = simd_normalize(SIMD3<Float>(0.4, -0.3, 1))
        let flat = simd_normalize(SIMD3<Float>(travel.x, 0, travel.z))
        let side = CameraPresetMath.pose(for: .sideOn90, focus: focus, travel: travel, sceneCenter: .zero, sceneRadius: 30)
        #expect(abs(simd_dot(simd_normalize(side.eye - focus), flat)) < 1e-5)
        #expect(abs(side.eye.y - focus.y) < 1e-5)
        let over = CameraPresetMath.pose(for: .overheadSeparation, focus: focus, travel: travel, sceneCenter: .zero, sceneRadius: 30)
        #expect(simd_distance(simd_normalize(over.eye - focus), SIMD3(0, 1, 0)) < 1e-5)
        #expect(simd_distance(over.up, flat) < 1e-5)
        let atlas = CameraPresetMath.pose(for: .mountainAtlas, focus: focus, travel: travel, sceneCenter: SIMD3(1, 1, 1), sceneRadius: 40)
        #expect(atlas.target == SIMD3(1, 1, 1))
        #expect(simd_distance(atlas.eye, atlas.target) > 40)
        let near = CameraPresetMath.pose(for: .sideOn90, focus: focus, travel: travel, sceneCenter: .zero, sceneRadius: 30, zoom: 0.5)
        #expect(simd_distance(near.eye, focus) < simd_distance(side.eye, focus))
        // The look-at matrix points -Z at the target, even straight down.
        for pose in [side, over, atlas] {
            let m = CameraPresetMath.lookAtTransform(pose)
            let forward = -SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z)
            #expect(simd_distance(forward, simd_normalize(pose.target - pose.eye)) < 1e-4)
            #expect(abs(simd_determinant(simd_float3x3(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z), SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z), SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))) - 1) < 1e-4)
        }
        #expect(StudioCameraPreset.allCases.map(\.rawValue) == [1, 2, 3, 4])
    }

    @Test func curveSamplerKeepsPeaks() {
        let time = (0..<1000).map { Double($0) / 100 }
        var values = time.map { sin($0) }
        values[537] = 9
        let buckets = CurveSampler.minMaxBuckets(time: time, values: values, start: 0, end: 9.99, buckets: 37)
        #expect(buckets.count == 37)
        #expect(buckets.map(\.max).max() == 9)
        #expect(buckets.allSatisfy { $0.min <= $0.max })
        #expect(CurveSampler.minMaxBuckets(time: time, values: values, start: 20, end: 30, buckets: 10).isEmpty)
        #expect(CurveSampler.minMaxBuckets(time: [], values: [], start: 0, end: 1, buckets: 10).isEmpty)
        #expect(CurveSampler.minMaxBuckets(time: time, values: values, start: 0, end: 10, buckets: 0).isEmpty)
    }

    @Test func slopeProfileSteps() {
        let turns = [
            TurnEvent(id: "a", dir: .left, startS: 0, endS: 1, apexS: 0.5, lidarMeanPitchDeg: 38),
            TurnEvent(id: "b", dir: .right, startS: 1, endS: 2, apexS: 1.5),
            TurnEvent(id: "c", dir: .left, startS: 2, endS: 3, apexS: 2.5, lidarMeanPitchDeg: 27)
        ]
        let p = SlopeProfile(turns: turns, lidar: .estimated, turnsState: .estimated)
        #expect(p.provenance == .estimated)
        #expect(p.source == .perTurn)
        #expect(p.pitchDeg(at: 0.2) == 38)
        #expect(p.pitchDeg(at: 1.5) == nil)
        #expect(p.pitchDeg(at: 2.9) == 27)
        #expect(p.pitchDeg(at: 3.0) == nil)
        #expect(SlopeProfile(turns: [turns[1]], lidar: .measured, turnsState: .estimated).provenance == .unavailable)
        // Measured LiDAR over estimated turn bounds is shown as estimated.
        #expect(SlopeProfile(turns: turns, lidar: .measured, turnsState: .estimated).provenance == .estimated)
    }

    @Test func imuInterpolationLeavesGapsOutsideRecording() {
        let imu = IMUG25Document(provenance: .measured, sampleRateHz: 100, timeS: [1, 1.01, 1.02], g25: [1, 2, 4])
        #expect(imu.g25(at: 0.5) == nil)
        #expect(imu.g25(at: 1.5) == nil)
        #expect(approx(imu.g25(at: 1.005)!, 1.5, 1e-6))
        #expect(approx(imu.g25(at: 1.02)!, 4, 1e-9))
    }
}
