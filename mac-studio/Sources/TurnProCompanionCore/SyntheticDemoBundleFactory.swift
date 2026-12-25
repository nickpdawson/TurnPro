import Foundation
import simd

/// A regular height grid in the scene frame (Y up). Used for the demo plinth
/// and for sampling surface height under a point.
public struct TerrainHeightField: Sendable, Equatable {
    public var originX: Float
    public var originZ: Float
    public var spacing: Float
    public var columns: Int
    public var rows: Int
    /// Row-major, `rows * columns`, row = Z index.
    public var heights: [Float]

    public init(originX: Float, originZ: Float, spacing: Float, columns: Int, rows: Int, heights: [Float]) {
        precondition(columns >= 2 && rows >= 2 && heights.count == columns * rows && spacing > 0)
        self.originX = originX
        self.originZ = originZ
        self.spacing = spacing
        self.columns = columns
        self.rows = rows
        self.heights = heights
    }

    public var minHeight: Float { heights.min() ?? 0 }
    public var maxHeight: Float { heights.max() ?? 0 }
    public var center: SIMD3<Float> {
        SIMD3(originX + spacing * Float(columns - 1) / 2, (minHeight + maxHeight) / 2, originZ + spacing * Float(rows - 1) / 2)
    }
    public var radius: Float {
        simd_length(SIMD2(spacing * Float(columns - 1), spacing * Float(rows - 1))) / 2
    }

    /// Bilinear height at (x, z), clamped to the grid edge.
    public func height(x: Float, z: Float) -> Float {
        let fx = min(max((x - originX) / spacing, 0), Float(columns - 1))
        let fz = min(max((z - originZ) / spacing, 0), Float(rows - 1))
        let c0 = min(Int(fx), columns - 2)
        let r0 = min(Int(fz), rows - 2)
        let tx = fx - Float(c0)
        let tz = fz - Float(r0)
        let h00 = heights[r0 * columns + c0]
        let h10 = heights[r0 * columns + c0 + 1]
        let h01 = heights[(r0 + 1) * columns + c0]
        let h11 = heights[(r0 + 1) * columns + c0 + 1]
        return (h00 * (1 - tx) + h10 * tx) * (1 - tz) + (h01 * (1 - tx) + h11 * tx) * tz
    }
}

/// The synthetic demo: a bundle plus the extras the studio shows with it.
public struct SyntheticDemo: Sendable {
    public var bundle: OutboardSceneBundle
    /// Third-lane target built from the same path with stronger technique.
    public var simulatedTarget: SomaTrack
    public var terrain: TerrainHeightField
}

/// Builds a fully synthetic clip so the studio opens with zero external files.
/// Every stream is labelled `simulated`; per-ski force stays `unavailable`.
/// No real skier, place, or recording is involved.
public enum SyntheticDemoBundleFactory {
    public static let modelName = "synthetic-demo/0.1"
    public static let clipID = "synthetic-demo"

    public static let jointNames = [
        "pelvis", "spine", "chest", "neck", "head",
        "left_hip", "left_knee", "left_ankle", "left_toe",
        "right_hip", "right_knee", "right_ankle", "right_toe",
        "left_clavicle", "left_shoulder", "left_elbow", "left_wrist",
        "right_clavicle", "right_shoulder", "right_elbow", "right_wrist"
    ]
    public static let parentIndices = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 2, 13, 14, 15, 2, 17, 18, 19]
    /// Skeleton local frame: Y up, the skier faces +Z, skier's left is +X.
    public static let restOffsets: [SIMD3<Float>] = [
        .zero, SIMD3(0, 0.12, 0), SIMD3(0, 0.18, 0), SIMD3(0, 0.20, 0), SIMD3(0, 0.12, 0.02),
        SIMD3(0.10, -0.06, 0), SIMD3(0, -0.44, 0), SIMD3(0, -0.43, 0), SIMD3(0, -0.07, 0.14),
        SIMD3(-0.10, -0.06, 0), SIMD3(0, -0.44, 0), SIMD3(0, -0.43, 0), SIMD3(0, -0.07, 0.14),
        SIMD3(0.05, 0.15, 0), SIMD3(0.13, 0, 0), SIMD3(0, -0.28, 0), SIMD3(0, -0.25, 0),
        SIMD3(-0.05, 0.15, 0), SIMD3(-0.13, 0, 0), SIMD3(0, -0.28, 0), SIMD3(0, -0.25, 0)
    ]

    // Path and slope parameters.
    static let duration = 12.0
    static let firstTurnStart = 0.5
    static let turnLength = 1.8
    static let turnCount = 6
    static let speed: Float = 7.0
    static let amplitude: Float = 4.0
    static let pitchTopDeg: Float = 30
    static let pitchBottomDeg: Float = 22
    static var runLength: Float { speed * Float(duration) }

    /// 29.97 fps presentation timestamps (1001/30000 s per frame).
    public static func ptsSeconds() -> [Double] {
        var pts: [Double] = []
        var i = 0
        while true {
            let t = Double(i) * 1001.0 / 30000.0
            if t > duration - 1e-9 { break }
            pts.append(t)
            i += 1
        }
        return pts
    }

    static func pitchRad(z: Float) -> Float {
        let a = pitchTopDeg * .pi / 180
        let b = (pitchBottomDeg - pitchTopDeg) * .pi / 180 / runLength
        return a + b * min(max(z, 0), runLength)
    }

    /// Analytic slope surface: pitch eases from 30 to 22 degrees downhill (+Z),
    /// with a slight camber and gentle rolls.
    public static func surfaceHeight(x: Float, z: Float) -> Float {
        let a = pitchTopDeg * .pi / 180
        let b = (pitchBottomDeg - pitchTopDeg) * .pi / 180 / runLength
        let zc = min(max(z, -20), runLength + 20)
        let base = (log(cos(a + b * zc)) - log(cos(a))) / b
        return base + 0.04 * x + 0.35 * sin(z * 0.11) * cos(x * 0.17)
    }

    static func turnSign(_ t: Double) -> Float {
        let k = Int(floor((t - firstTurnStart) / turnLength))
        return k % 2 == 0 ? 1 : -1
    }

    /// Right turns (positive sign) are the stronger side in this demo.
    static func isRight(_ t: Double) -> Bool { turnSign(t) > 0 }

    static func pathPoint(_ t: Double) -> SIMD3<Float> {
        let phase = Float.pi * Float((t - firstTurnStart) / turnLength)
        let x = amplitude * sin(phase)
        let z = speed * Float(t)
        return SIMD3(x, surfaceHeight(x: x, z: z), z)
    }

    static func heading(_ t: Double) -> Float {
        let phase = Float.pi * Float((t - firstTurnStart) / turnLength)
        let dx = amplitude * Float.pi / Float(turnLength) * cos(phase)
        return atan2(dx, speed)
    }

    static func quat(_ angle: Float, _ axis: SIMD3<Float>) -> simd_quatf { simd_quatf(angle: angle, axis: axis) }

    struct Technique {
        var inclinationDeg: (strong: Float, weak: Float)
        var separationGain: (strong: Float, weak: Float)
    }

    static let skierTechnique = Technique(inclinationDeg: (34, 20), separationGain: (0.75, 0.30))
    static let targetTechnique = Technique(inclinationDeg: (36, 36), separationGain: (0.85, 0.85))

    static func makeTrack(pts: [Double], technique: Technique, provenance: ProvenanceState) throws -> SomaTrack {
        let n = pts.count
        let j = jointNames.count
        var rootT: [Float] = []
        var rootR: [Float] = []
        var jointR: [Float] = []
        var occ: [Float] = []
        var com: [Float] = []
        rootT.reserveCapacity(n * 3)
        rootR.reserveCapacity(n * 4)
        jointR.reserveCapacity(n * j * 4)
        let xAxis = SIMD3<Float>(1, 0, 0)
        let yAxis = SIMD3<Float>(0, 1, 0)
        let zAxis = SIMD3<Float>(0, 0, 1)
        for t in pts {
            let p = pathPoint(t)
            let psi = heading(t)
            let phase = Float.pi * Float((t - firstTurnStart) / turnLength)
            let strong = isRight(t)
            let inc = (strong ? technique.inclinationDeg.strong : technique.inclinationDeg.weak) * .pi / 180
            let roll = inc * sin(phase)                      // + leans toward skier's right
            let pitch = pitchRad(z: p.z)
            let qRoot = quat(psi, yAxis) * quat(pitch, xAxis) * quat(roll, zAxis)
            let pelvis = p + qRoot.act(SIMD3(0, 0.92, 0))

            let gain = strong ? technique.separationGain.strong : technique.separationGain.weak
            let flex = (0.45 + 0.25 * sin(phase) * sin(phase)) as Float
            var local = [simd_quatf](repeating: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), count: j)
            local[0] = qRoot
            local[1] = quat(-gain * psi * 0.6, yAxis) * quat(-0.45 * roll, zAxis) * quat(0.25, xAxis)
            local[2] = quat(-gain * psi * 0.4, yAxis)
            local[4] = quat(-0.2, xAxis)
            for (hip, knee, ankle) in [(5, 6, 7), (9, 10, 11)] {
                local[hip] = quat(-flex, xAxis)
                local[knee] = quat(1.5 * flex, xAxis)
                local[ankle] = quat(-0.5 * flex, xAxis)
            }
            local[14] = quat(-0.35, zAxis) * quat(-0.3, xAxis)
            local[15] = quat(-0.7, xAxis)
            local[18] = quat(0.35, zAxis) * quat(-0.3, xAxis)
            local[19] = quat(-0.7, xAxis)

            // FK for the centre of mass (mean joint position is enough for a demo).
            var worldR = local
            var worldP = [SIMD3<Float>](repeating: pelvis, count: j)
            for k in 1..<j {
                let parent = parentIndices[k]
                worldR[k] = worldR[parent] * local[k]
                worldP[k] = worldP[parent] + worldR[parent].act(restOffsets[k])
            }
            let c = worldP.reduce(SIMD3<Float>.zero, +) / Float(j)

            rootT += [pelvis.x, pelvis.y, pelvis.z]
            rootR += [qRoot.imag.x, qRoot.imag.y, qRoot.imag.z, qRoot.real]
            for q in local { jointR += [q.imag.x, q.imag.y, q.imag.z, q.real] }
            for k in 0..<j {
                // Lower legs fade a little mid-turn, like spray hiding the boots.
                let lower = [6, 7, 8, 10, 11, 12].contains(k)
                occ.append(lower ? 0.15 + 0.35 * sin(phase) * sin(phase) : 0.05)
            }
            com += [c.x, c.y, c.z]
        }
        return try SomaTrack(
            jointNames: jointNames,
            parentIndices: parentIndices,
            frameCount: n,
            rootTranslation: rootT,
            rootRotation: rootR,
            jointRotations: jointR,
            jointOcclusion: occ,
            comWorld: com,
            restOffsets: restOffsets,
            provenance: provenance
        )
    }

    static func makeIMU() -> IMUG25Document {
        let rate = 100.0
        var time: [Double] = []
        var g: [Double] = []
        var roll: [Double] = []
        var pitch: [Double] = []
        var i = 0
        while Double(i) / rate <= duration {
            let t = Double(i) / rate
            var value = 1.0
            let u = (t - firstTurnStart) / turnLength
            if u >= 0, u < Double(turnCount) {
                let s = sin(Double.pi * u)
                value += (isRight(t) ? 0.95 : 0.45) * s * s
            }
            value += 0.03 * sin(2 * .pi * 7.3 * t) + 0.02 * sin(2 * .pi * 3.1 * t + 1)
            time.append((t * 100_000).rounded() / 100_000)
            g.append(value)
            roll.append(Double(30 * sin(Float.pi * Float(u))))
            pitch.append(-60 + 5 * sin(2 * .pi * 0.5 * t))
            i += 1
        }
        return IMUG25Document(
            provenance: .simulated,
            sampleRateHz: rate,
            timeS: time,
            g25: g,
            rollDeg: roll,
            pitchDeg: pitch,
            timeAlignment: IMUTimeAlignment(state: .simulated, note: "Synthetic demo; no recording.")
        )
    }

    static func makeTurns(imu: IMUG25Document) -> TurnsDocument {
        var turns: [TurnEvent] = []
        for k in 0..<turnCount {
            let start = firstTurnStart + Double(k) * turnLength
            let end = start + turnLength
            let apex = start + turnLength / 2
            let right = k % 2 == 0
            let window = zip(imu.timeS, imu.g25).filter { $0.0 >= start && $0.0 <= end }.map(\.1)
            let mid = pathPoint(apex)
            turns.append(TurnEvent(
                id: "T\(k + 1)",
                dir: right ? .right : .left,
                outside: right ? "Left" : "Right",
                startS: start,
                endS: end,
                apexS: apex,
                peakG: ((window.max() ?? 1) * 1000).rounded() / 1000,
                floorG: ((window.min() ?? 1) * 1000).rounded() / 1000,
                lidarMeanPitchDeg: Double((pitchRad(z: mid.z) * 180 / .pi * 10).rounded() / 10),
                lidarCamberDeg: 2.3,
                speedMph: Double(speed) * 2.23694,
                note: right ? "Synthetic: stronger side." : "Synthetic: weaker side, less separation."
            ))
        }
        return TurnsDocument(provenance: .simulated, noteProvenance: .simulated, turns: turns)
    }

    public static func makeTerrain(spacing: Float = 2) -> TerrainHeightField {
        let minX: Float = -30, maxX: Float = 30
        let minZ: Float = -16, maxZ = runLength + 16
        let columns = Int(((maxX - minX) / spacing).rounded()) + 1
        let rows = Int(((maxZ - minZ) / spacing).rounded()) + 1
        var heights: [Float] = []
        heights.reserveCapacity(columns * rows)
        for r in 0..<rows {
            for c in 0..<columns {
                heights.append(surfaceHeight(x: minX + Float(c) * spacing, z: minZ + Float(r) * spacing))
            }
        }
        return TerrainHeightField(originX: minX, originZ: minZ, spacing: spacing, columns: columns, rows: rows, heights: heights)
    }

    public static func make() -> SyntheticDemo {
        let pts = ptsSeconds()
        // The inputs are fixed and valid; a failure here is a programming error.
        let timeline = try! FrameTimeline(ptsSeconds: pts, sourceState: .simulated, endSeconds: duration)
        let track = try! makeTrack(pts: pts, technique: skierTechnique, provenance: .simulated)
        let target = try! makeTrack(pts: pts, technique: targetTechnique, provenance: .simulated)
        let imu = makeIMU()
        let turns = makeTurns(imu: imu)
        let manifest = OutboardSceneManifest(
            clipID: clipID,
            videoFilename: nil,
            fpsNominal: 29.97,
            durationS: duration,
            pipelineVersion: modelName,
            provenance: ManifestProvenance(
                imu: .simulated,
                lidar: .simulated,
                pose3D: .simulated,
                turns: .simulated,
                coaching: .simulated,
                perSkiForce: .unavailable
            )
        )
        let bundle = OutboardSceneBundle(
            rootURL: nil,
            manifest: manifest,
            timeline: timeline,
            track: track,
            imu: imu,
            turns: turns,
            isSynthetic: true
        )
        return SyntheticDemo(bundle: bundle, simulatedTarget: target, terrain: makeTerrain())
    }
}
