import CoreMedia
import Foundation

public enum FrameTimelineError: Error, Equatable, Sendable {
    case unsupportedSchema(String)
    case empty
    case frameCountMismatch(declared: Int, actual: Int)
    case nonFinite(index: Int)
    case nonIncreasing(index: Int)
    case negativeStart
}

/// The one clock (`frame_timeline/1.0`).
///
/// Video, the 3D rig, the IMU curve and turn pills all turn time into a frame
/// through this presentation-timestamp table. Nominal frame-rate arithmetic is
/// never used to index frames, so variable-frame-rate clips stay exact.
public struct FrameTimeline: Sendable, Equatable {
    public let ptsSeconds: [Double]
    public let sourceState: ProvenanceState
    /// End of the last frame's display interval.
    public let endSeconds: Double
    /// Median frame interval. Display only; never used to index.
    public let medianFrameInterval: Double
    /// Absorbs floating-point jitter at frame boundaries. Always under half
    /// the shortest frame interval, so it can never cross into the next frame.
    public let boundaryEpsilon: Double

    public var frameCount: Int { ptsSeconds.count }
    public var startSeconds: Double { ptsSeconds[0] }
    public var lastFrameSeconds: Double { ptsSeconds[ptsSeconds.count - 1] }

    public init(ptsSeconds: [Double], sourceState: ProvenanceState, endSeconds: Double? = nil) throws {
        guard let first = ptsSeconds.first else { throw FrameTimelineError.empty }
        guard first.isFinite else { throw FrameTimelineError.nonFinite(index: 0) }
        guard first >= 0 else { throw FrameTimelineError.negativeStart }
        var intervals: [Double] = []
        intervals.reserveCapacity(ptsSeconds.count)
        for i in 1..<max(ptsSeconds.count, 1) {
            guard ptsSeconds[i].isFinite else { throw FrameTimelineError.nonFinite(index: i) }
            guard ptsSeconds[i] > ptsSeconds[i - 1] else { throw FrameTimelineError.nonIncreasing(index: i) }
            intervals.append(ptsSeconds[i] - ptsSeconds[i - 1])
        }
        let median: Double
        let shortest: Double
        if intervals.isEmpty {
            median = 1.0 / 30.0
            shortest = median
        } else {
            let sorted = intervals.sorted()
            median = sorted[sorted.count / 2]
            shortest = sorted[0]
        }
        let last = ptsSeconds[ptsSeconds.count - 1]
        if let endSeconds, endSeconds.isFinite, endSeconds > last {
            self.endSeconds = endSeconds
        } else {
            self.endSeconds = last + median
        }
        self.ptsSeconds = ptsSeconds
        self.sourceState = sourceState
        self.medianFrameInterval = median
        self.boundaryEpsilon = min(1e-6, shortest * 0.25)
    }

    public init(document: FrameTimelineDocument, endSeconds: Double? = nil) throws {
        guard document.schemaVersion == FrameTimelineDocument.schemaVersion else {
            throw FrameTimelineError.unsupportedSchema(document.schemaVersion)
        }
        guard document.frameCount == document.ptsSeconds.count else {
            throw FrameTimelineError.frameCountMismatch(declared: document.frameCount, actual: document.ptsSeconds.count)
        }
        try self.init(ptsSeconds: document.ptsSeconds, sourceState: document.sourceState, endSeconds: endSeconds)
    }

    /// Index of the last frame whose PTS is at or before `seconds`. O(log N).
    /// Non-finite and pre-start values clamp to 0; values past the end clamp
    /// to the last frame.
    public func frameIndex(at seconds: Double) -> Int {
        guard seconds.isFinite else { return 0 }
        let cutoff = seconds + boundaryEpsilon
        var low = 0
        var high = ptsSeconds.count
        while low < high {
            let mid = (low + high) >> 1
            if ptsSeconds[mid] <= cutoff { low = mid + 1 } else { high = mid }
        }
        return max(low - 1, 0)
    }

    public func frameIndex(at time: CMTime) -> Int {
        guard time.isNumeric else { return 0 }
        return frameIndex(at: time.seconds)
    }

    public func clampedFrame(_ index: Int) -> Int {
        min(max(index, 0), ptsSeconds.count - 1)
    }

    /// Exact stored PTS for a frame, clamped to the table.
    public func seconds(forFrame index: Int) -> Double {
        ptsSeconds[clampedFrame(index)]
    }

    /// Microsecond-timescale time of the stored PTS.
    public func cmTime(forFrame index: Int) -> CMTime {
        CMTime(value: CMTimeValue((seconds(forFrame: index) * 1_000_000).rounded()), timescale: 1_000_000)
    }

    /// Where a zero-tolerance seek should land to show `index`. Stored PTS are
    /// rounded (the exporter keeps 6 decimals), so seeking to the stored value
    /// can land a hair before the real presentation time and show the previous
    /// frame. A small step into the frame absorbs that rounding.
    public func seekSeconds(forFrame index: Int) -> Double {
        var duration = frameDuration(atFrame: index)
        if !(duration > 0) { duration = medianFrameInterval }
        return seconds(forFrame: index) + min(0.25 * duration, 0.001)
    }

    /// `seekSeconds(forFrame:)` on a microsecond timescale, rounded up so the
    /// target never falls back across the rounding it is meant to absorb.
    public func seekCMTime(forFrame index: Int) -> CMTime {
        CMTime(value: CMTimeValue((seekSeconds(forFrame: index) * 1_000_000).rounded(.up)), timescale: 1_000_000)
    }

    /// Snaps any time to the PTS of the frame on screen at that time.
    public func snappedSeconds(_ seconds: Double) -> Double {
        self.seconds(forFrame: frameIndex(at: seconds))
    }

    /// Steps by whole frames from the frame on screen at `seconds`.
    public func step(from seconds: Double, by frames: Int) -> Double {
        self.seconds(forFrame: frameIndex(at: seconds) + frames)
    }

    public func frameDuration(atFrame index: Int) -> Double {
        let i = clampedFrame(index)
        return i + 1 < ptsSeconds.count ? ptsSeconds[i + 1] - ptsSeconds[i] : endSeconds - ptsSeconds[i]
    }

    public func clampedTime(_ seconds: Double) -> Double {
        guard seconds.isFinite else { return startSeconds }
        return min(max(seconds, startSeconds), lastFrameSeconds)
    }

    /// Bracketing frames and alpha in [0, 1] for in-between drawing during
    /// playback. Alpha comes from real PTS spacing, never nominal rate.
    public func interpolation(at seconds: Double) -> (lower: Int, upper: Int, alpha: Float) {
        let t = clampedTime(seconds)
        let lower = frameIndex(at: t)
        let upper = min(lower + 1, ptsSeconds.count - 1)
        guard upper != lower else { return (lower, lower, 0) }
        let span = ptsSeconds[upper] - ptsSeconds[lower]
        let alpha = span > 0 ? (t - ptsSeconds[lower]) / span : 0
        return (lower, upper, Float(min(max(alpha, 0), 1)))
    }
}
