import CoreMedia
import Foundation
import Testing
@testable import TurnProCompanionCore

@Suite("frame_timeline/1.0 one clock")
struct FrameTimelineTests {
    @Test func rejectsBadTables() {
        #expect(throws: FrameTimelineError.empty) { try FrameTimeline(ptsSeconds: [], sourceState: .measured) }
        #expect(throws: FrameTimelineError.nonIncreasing(index: 2)) { try FrameTimeline(ptsSeconds: [0, 0.1, 0.1], sourceState: .measured) }
        #expect(throws: FrameTimelineError.nonIncreasing(index: 1)) { try FrameTimeline(ptsSeconds: [0.2, 0.1], sourceState: .measured) }
        #expect(throws: FrameTimelineError.nonFinite(index: 1)) { try FrameTimeline(ptsSeconds: [0, .nan], sourceState: .measured) }
        #expect(throws: FrameTimelineError.nonFinite(index: 0)) { try FrameTimeline(ptsSeconds: [.infinity], sourceState: .measured) }
        #expect(throws: FrameTimelineError.negativeStart) { try FrameTimeline(ptsSeconds: [-0.1, 0], sourceState: .measured) }
    }

    @Test func documentChecks() throws {
        var doc = FrameTimelineDocument(ptsSeconds: [0, 0.5], sourceState: .measured)
        doc.frameCount = 3
        #expect(throws: FrameTimelineError.frameCountMismatch(declared: 3, actual: 2)) { try FrameTimeline(document: doc) }
        doc.frameCount = 2
        doc.schemaVersion = "frame_timeline/2.0"
        #expect(throws: FrameTimelineError.unsupportedSchema("frame_timeline/2.0")) { try FrameTimeline(document: doc) }
        let decoded = try JSONDecoder().decode(FrameTimelineDocument.self, from: Data(#"{"schema_version":"frame_timeline/1.0","frame_count":2,"pts_seconds":[0,0.04],"source_state":"estimated"}"#.utf8))
        #expect(try FrameTimeline(document: decoded).sourceState == .estimated)
    }

    @Test func exactAndBoundaryLookups() throws {
        let pts = (0..<600).map { Double($0) * 1001.0 / 30000.0 }
        let tl = try FrameTimeline(ptsSeconds: pts, sourceState: .measured)
        for i in [0, 1, 299, 599] {
            #expect(tl.frameIndex(at: pts[i]) == i)
            // Representation jitter just below a boundary still lands on the frame.
            #expect(tl.frameIndex(at: pts[i] - 1e-9) == i)
            #expect(tl.seconds(forFrame: i) == pts[i])
        }
        #expect(tl.frameIndex(at: (pts[10] + pts[11]) / 2) == 10)
        #expect(tl.frameIndex(at: pts[11] - 1e-4) == 10)
        #expect(tl.frameIndex(at: -5) == 0)
        #expect(tl.frameIndex(at: 1e9) == 599)
        #expect(tl.frameIndex(at: .nan) == 0)
        #expect(tl.frameIndex(at: CMTime.invalid) == 0)
        // 29.97 fps: nominal-rate math drifts a frame by 20 s; the table does not.
        let t20 = pts[599]
        #expect(Int(t20 * 29.97) != 599)
        #expect(tl.frameIndex(at: t20) == 599)
    }

    @Test func variableFrameRateClampsAndSteps() throws {
        let pts: [Double] = [0, 0.010, 0.050, 0.051, 0.200, 0.400]
        let tl = try FrameTimeline(ptsSeconds: pts, sourceState: .measured, endSeconds: 0.45)
        #expect(tl.frameIndex(at: 0.0505) == 2)
        #expect(tl.frameIndex(at: 0.051) == 3)
        #expect(tl.frameIndex(at: 0.39) == 4)
        #expect(tl.frameDuration(atFrame: 3) == pts[4] - pts[3])
        #expect(approx(tl.frameDuration(atFrame: 5), 0.05))
        #expect(tl.endSeconds == 0.45)
        #expect(tl.step(from: 0.0505, by: 1) == 0.051)
        #expect(tl.step(from: 0.0, by: -3) == 0)
        #expect(tl.step(from: 0.39, by: 50) == 0.4)
        #expect(tl.snappedSeconds(0.3) == 0.2)
        #expect(tl.clampedTime(-1) == 0)
        #expect(tl.clampedTime(9) == 0.4)
        // Epsilon never exceeds a quarter of the shortest interval.
        #expect(tl.boundaryEpsilon <= 0.001 / 4)
    }

    @Test func interpolationBounds() throws {
        let pts: [Double] = [0, 0.1, 0.15, 0.4]
        let tl = try FrameTimeline(ptsSeconds: pts, sourceState: .estimated)
        for t in stride(from: -0.2, through: 0.6, by: 0.013) {
            let s = tl.interpolation(at: t)
            #expect(s.alpha >= 0 && s.alpha <= 1)
            #expect(s.lower <= s.upper && s.upper - s.lower <= 1)
            #expect((0..<4).contains(s.lower) && (0..<4).contains(s.upper))
        }
        let mid = tl.interpolation(at: 0.125)
        #expect(mid.lower == 1 && mid.upper == 2 && approx(mid.alpha, 0.5))
        let end = tl.interpolation(at: 5)
        #expect(end.lower == 3 && end.upper == 3 && end.alpha == 0)
        #expect(tl.interpolation(at: .nan).lower == 0)
    }

    @Test func cmTimeRoundTrip() throws {
        let pts = (0..<300).map { Double($0) / 59.94 }
        let tl = try FrameTimeline(ptsSeconds: pts, sourceState: .measured)
        for i in stride(from: 0, to: 300, by: 7) {
            #expect(tl.frameIndex(at: tl.cmTime(forFrame: i)) == i)
        }
    }

    /// The exporter rounds PTS to 6 decimals. At 1001/30000 the stored value
    /// often sits just below the real presentation time, so a seek to it
    /// would show the previous frame. The seek target must land inside the
    /// real frame interval, and map back to the same frame.
    @Test(arguments: [1001.0 / 30000.0, 1001.0 / 60000.0, 1.0 / 30.0])
    func seekTargetsLandInsideTheRealFrame(interval: Double) throws {
        let n = 2000
        let real = (0...n).map { Double($0) * interval }
        let stored = real.dropLast().map { ($0 * 1_000_000).rounded() / 1_000_000 }
        let tl = try FrameTimeline(ptsSeconds: Array(stored), sourceState: .measured)
        var roundedDown = 0
        for i in 0..<n {
            if stored[i] < real[i] { roundedDown += 1 }
            let target = tl.seekSeconds(forFrame: i)
            #expect(target >= real[i] && target < real[i + 1], "frame \(i)")
            let cm = tl.seekCMTime(forFrame: i).seconds
            #expect(cm >= real[i] && cm < real[i + 1], "frame \(i) (CMTime)")
            #expect(tl.frameIndex(at: target) == i)
        }
        if interval != 1.0 / 30.0 { #expect(roundedDown > 0) }
    }

    /// Binary search must agree with a linear scan on a large irregular table.
    @Test func logarithmicLookupMatchesLinearScan() throws {
        var pts: [Double] = []
        var t = 0.0
        var rng = SplitMix(seed: 42)
        for _ in 0..<40_000 {
            pts.append(t)
            t += 0.004 + Double(rng.next() % 1000) / 100_000
        }
        let tl = try FrameTimeline(ptsSeconds: pts, sourceState: .measured)
        for _ in 0..<1_500 {
            let q = Double(rng.next() % 1_000_000) / 1_000_000 * (t + 1) - 0.5
            var linear = 0
            for (i, p) in pts.enumerated() where p <= q + tl.boundaryEpsilon { linear = i }
            #expect(tl.frameIndex(at: q) == linear)
            if tl.frameIndex(at: q) != linear { break }
        }
    }

    @Test func largeTableLookupIsFast() throws {
        let pts = (0..<2_000_000).map { Double($0) / 120 }
        let tl = try FrameTimeline(ptsSeconds: pts, sourceState: .measured)
        let clock = ContinuousClock()
        var sink = 0
        let elapsed = clock.measure {
            for k in 0..<200_000 { sink &+= tl.frameIndex(at: Double(k % 16_000) + 0.3) }
        }
        #expect(sink > 0)
        // 200k lookups on 2M frames: a linear scan would take minutes.
        #expect(elapsed < .seconds(2))
    }
}

struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}
