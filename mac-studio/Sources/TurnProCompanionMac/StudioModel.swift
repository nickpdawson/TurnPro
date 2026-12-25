import AVFoundation
import Foundation
import Observation
import simd
import TurnProCompanionCore

/// One lane drawn in the viewport.
struct LaneState: Equatable {
    enum Role: Equatable { case live, ghost, third }
    var role: Role
    var pose: SkeletonPose
    var provenance: ProvenanceState
    var label: String
}

struct ThirdLane {
    var track: SomaTrack
    var timeline: FrameTimeline
    var turns: [TurnEvent]
    var kind: ReferenceLaneKind
    var label: String
}

@MainActor
@Observable
final class StudioModel {
    private(set) var bundle: OutboardSceneBundle
    private(set) var terrain: TerrainHeightField?
    private(set) var thirdLane: ThirdLane?
    private(set) var roles: JointRoles?
    private(set) var mirrorMap: [Int]
    private(set) var trajectory: [SIMD3<Float>] = []
    private(set) var sceneCenter: SIMD3<Float> = .zero
    private(set) var sceneRadius: Float = 20
    /// Bumped whenever the scene content (not just time) changes.
    private(set) var sceneGeneration = 0

    var currentTime: Double = 0
    private(set) var isPlaying = false
    private(set) var playbackRate: Double = 1
    var preset: StudioCameraPreset = .overheadSeparation
    var zoom: Float = 1
    var atlasYawDeg: Float = 0
    var showThirdLane = true
    var turnPair: TurnPair?
    var jumpPhase: TurnPhase = .apex
    var isMuted = true
    var errorMessage: String?
    var showServerSheet = false
    var showWarnings = false

    let video = VideoController()
    @ObservationIgnored private var clockTask: Task<Void, Never>?
    /// Unpacked archives backing the current bundle and reference lane.
    @ObservationIgnored private var bundleTempDir: URL?
    /// Bumped by every open; a load that finishes after a newer open is dropped.
    @ObservationIgnored private var openToken = 0
    @ObservationIgnored private var referenceToken = 0
    @ObservationIgnored private var referenceTempDir: URL?

    init() {
        let demo = SyntheticDemoBundleFactory.make()
        bundle = demo.bundle
        terrain = demo.terrain
        mirrorMap = JointRoles.mirrorMap(for: demo.bundle.track.jointNames)
        roles = JointRoles(track: demo.bundle.track)
        thirdLane = ThirdLane(track: demo.simulatedTarget, timeline: demo.bundle.timeline, turns: demo.bundle.turns.turns, kind: .simulatedTarget, label: "Target")
        configureForBundle()
        video.onTime = { [weak self] seconds in self?.videoTimeChanged(seconds) }
        video.onEnded = { [weak self] in self?.pause() }
    }

    var timeline: FrameTimeline { bundle.timeline }
    var currentFrame: Int { timeline.frameIndex(at: currentTime) }
    var currentTurn: TurnEvent? { bundle.turn(at: currentTime) }
    var hasVideo: Bool { bundle.videoURL != nil }

    // MARK: Loading

    func loadDemo() {
        openToken += 1
        referenceToken += 1
        let demo = SyntheticDemoBundleFactory.make()
        install(demo.bundle, terrain: demo.terrain, tempDir: nil)
        replaceReferenceTempDir(nil)
        thirdLane = ThirdLane(track: demo.simulatedTarget, timeline: demo.bundle.timeline, turns: demo.bundle.turns.turns, kind: .simulatedTarget, label: "Target")
    }

    /// Opens a bundle directory, a manifest.json, an outboard_scene.zip, or
    /// pairs a .mov/.mp4 with the current bundle. Unpacking and decoding run
    /// off the main actor. Returns false and sets `errorMessage` when nothing
    /// was opened.
    @discardableResult
    func open(_ url: URL, serverProvenance: ManifestProvenance? = nil) async -> Bool {
        if ["mov", "mp4", "m4v"].contains(url.pathExtension.lowercased()) {
            pairVideo(url)
            return true
        }
        openToken += 1
        referenceToken += 1
        let token = openToken
        do {
            var (loaded, tempDir) = try await Self.loadOffMain(url)
            // A later open started while this one loaded: it wins.
            guard token == openToken else {
                if let tempDir { try? FileManager.default.removeItem(at: tempDir) }
                return false
            }
            if let serverProvenance { loaded.foldServerProvenance(serverProvenance) }
            install(loaded, terrain: nil, tempDir: tempDir)
            thirdLane = nil
            replaceReferenceTempDir(nil)
            return true
        } catch {
            if token == openToken { errorMessage = (error as? LocalizedError)?.errorDescription ?? "\(error)" }
            return false
        }
    }

    /// Loads a second bundle as the recorded reference lane.
    func openReference(_ url: URL) async {
        // A pending main open keeps going; a new main bundle or demo drops
        // this reference, since it was meant for the bundle on screen.
        referenceToken += 1
        let token = referenceToken
        let mainToken = openToken
        do {
            let (ref, tempDir) = try await Self.loadOffMain(url)
            guard token == referenceToken, mainToken == openToken else {
                if let tempDir { try? FileManager.default.removeItem(at: tempDir) }
                return
            }
            thirdLane = ThirdLane(
                track: ref.track,
                timeline: ref.timeline,
                turns: ref.turns.turns,
                // The lane locks onto the reference's turns, so their state counts too.
                kind: .referenceClip(pose: ref.display.pose3D, turns: ref.display.turns),
                label: "Reference \(ref.manifest.clipID)"
            )
            replaceReferenceTempDir(tempDir)
            showThirdLane = true
            sceneGeneration += 1
        } catch {
            if token == referenceToken, mainToken == openToken {
                errorMessage = (error as? LocalizedError)?.errorDescription ?? "\(error)"
            }
        }
    }

    /// Unpacks (for a zip) and decodes a bundle on a background task.
    /// Returns the bundle and the temporary directory that now backs it.
    nonisolated private static func loadOffMain(_ url: URL) async throws -> (OutboardSceneBundle, URL?) {
        try await Task.detached(priority: .userInitiated) {
            guard url.pathExtension.lowercased() == "zip" else {
                return (try SceneBundleLoader.load(from: url), nil)
            }
            let tmp = newTempDir()
            do {
                let dir = try BundleArchive.extract(zip: url, to: tmp)
                return (try SceneBundleLoader.load(from: dir), tmp)
            } catch {
                try? FileManager.default.removeItem(at: tmp)
                throw error
            }
        }.value
    }

    /// Called by the scene once the rig USDZ has loaded. Swaps guessed bone
    /// lengths for the rig's rest translations when every joint is covered.
    /// `generation` is the scene the rig was loaded for; a rig that finishes
    /// loading after another bundle opened is ignored.
    func applyRigRestOffsets(_ translations: [String: SIMD3<Float>], generation: Int) {
        guard generation == sceneGeneration, bundle.track.restSource == .guessed else { return }
        if bundle.applyRigRestOffsets(translations) {
            showWarnings = showWarnings && !bundle.warnings.isEmpty
        }
    }

    /// Removes every unpacked archive. Called on quit.
    func removeTempDirs() {
        for dir in [bundleTempDir, referenceTempDir].compactMap({ $0 }) {
            try? FileManager.default.removeItem(at: dir)
        }
        bundleTempDir = nil
        referenceTempDir = nil
    }

    private func replaceReferenceTempDir(_ dir: URL?) {
        if let old = referenceTempDir, old != dir { try? FileManager.default.removeItem(at: old) }
        referenceTempDir = dir
    }

    func setTerrainPlinth(_ url: URL) {
        bundle.terrainPlinthURL = url
        sceneGeneration += 1
    }

    nonisolated private static func newTempDir() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("turnpro-studio-\(UUID().uuidString)", isDirectory: true)
    }

    private func pairVideo(_ url: URL) {
        // The internal clock would keep driving the 3D view while the new video sits paused.
        pause()
        bundle.videoURL = url
        video.load(url: url, muted: isMuted)
        seek(to: currentTime)
    }

    private func install(_ newBundle: OutboardSceneBundle, terrain newTerrain: TerrainHeightField?, tempDir: URL?) {
        pause()
        bundle = newBundle
        if let old = bundleTempDir, old != tempDir { try? FileManager.default.removeItem(at: old) }
        bundleTempDir = tempDir
        terrain = newTerrain
        mirrorMap = JointRoles.mirrorMap(for: newBundle.track.jointNames)
        roles = JointRoles(track: newBundle.track)
        configureForBundle()
        showWarnings = !newBundle.warnings.isEmpty
    }

    private func configureForBundle() {
        let track = bundle.track
        trajectory = track.drawableRootPositions
        if trajectory.isEmpty { trajectory = [track.rootPosition(frame: 0)] }
        let lo = trajectory.reduce(SIMD3<Float>(repeating: .infinity)) { simd_min($0, $1) }
        let hi = trajectory.reduce(SIMD3<Float>(repeating: -.infinity)) { simd_max($0, $1) }
        if let terrain {
            sceneCenter = terrain.center
            sceneRadius = terrain.radius
        } else {
            sceneCenter = (lo + hi) / 2
            sceneRadius = max(simd_length(hi - lo) / 2, 5)
        }
        turnPair = MirroredTurnComparator.suggestPair(bundle.turns.turns)
        currentTime = timeline.startSeconds
        if let url = bundle.videoURL {
            video.load(url: url, muted: isMuted)
            // A clip whose first PTS is above zero would otherwise show frame 0 of the file.
            seek(to: timeline.startSeconds)
        } else {
            video.unload()
        }
        sceneGeneration += 1
    }

    // MARK: Clock

    func togglePlay() { isPlaying ? pause() : play() }

    func play() {
        guard !isPlaying else { return }
        if currentTime >= timeline.lastFrameSeconds { seek(to: timeline.startSeconds) }
        isPlaying = true
        if hasVideo {
            video.play(rate: Float(playbackRate))
        } else {
            startInternalClock()
        }
    }

    func setPlaybackRate(_ rate: Double) {
        playbackRate = rate
        if isPlaying && hasVideo { video.play(rate: Float(rate)) }
    }

    func pause() {
        guard isPlaying else { return }
        isPlaying = false
        clockTask?.cancel()
        clockTask = nil
        video.pause()
        // Land on an exact frame so every view shows the same frame.
        seek(to: currentTime)
    }

    private func startInternalClock() {
        clockTask?.cancel()
        clockTask = Task { @MainActor [weak self] in
            let clock = ContinuousClock()
            var last = clock.now
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(8))
                guard let self, self.isPlaying else { return }
                let now = clock.now
                let dt = Double((now - last).components.attoseconds) / 1e18 + Double((now - last).components.seconds)
                last = now
                let next = self.currentTime + dt * self.playbackRate
                if next >= self.timeline.lastFrameSeconds {
                    self.currentTime = self.timeline.lastFrameSeconds
                    self.pause()
                    return
                }
                self.currentTime = next
            }
        }
    }

    private func videoTimeChanged(_ seconds: Double) {
        guard isPlaying else { return }
        currentTime = timeline.clampedTime(seconds)
    }

    /// Every scrub, step and pill jump goes through here and lands on a frame PTS.
    func seek(to seconds: Double) {
        let snapped = timeline.snappedSeconds(timeline.clampedTime(seconds))
        currentTime = snapped
        if hasVideo && !isPlaying {
            video.seekExact(timeline.seekCMTime(forFrame: timeline.frameIndex(at: snapped)))
        }
    }

    func step(by frames: Int) {
        if isPlaying { pause() }
        seek(to: timeline.step(from: currentTime, by: frames))
    }

    func jump(to turn: TurnEvent, phase: TurnPhase) {
        if isPlaying { pause() }
        seek(to: turn.timestamp(for: phase))
    }

    func setMuted(_ muted: Bool) {
        isMuted = muted
        video.player.isMuted = muted
    }

    // MARK: Lanes

    /// Paused: exact frame. Playing: interpolated between bracketing frames.
    /// No pose on frames the exporter marks unavailable.
    func liveSample() -> PoseSample {
        bundle.poseSample(at: currentTime, interpolate: isPlaying)
    }

    var travelDirection: SIMD3<Float> {
        TrackKinematics.travelDirection(track: bundle.track, frame: currentFrame)
    }

    var ghostProvenance: ProvenanceState {
        MirroredTurnComparator.ghostProvenance(pose3D: bundle.display.pose3D, turns: bundle.display.turns)
    }

    /// The mirrored strong turn, phase-locked onto the weak turn. Nil outside
    /// the weak turn, or when either side has no pose at that instant.
    func ghostLane(live: SkeletonPose?) -> LaneState? {
        guard let live, let pair = turnPair, pair.weak.contains(currentTime) else { return nil }
        let t = MirroredTurnComparator.phaseLockedTime(currentTime, from: pair.weak, to: pair.strong)
        let sample = bundle.poseSample(at: t, interpolate: isPlaying)
        guard let strongPose = sample.pose else { return nil }
        let plane = MirrorPlane(point: strongPose.positions[0], fallLine: TrackKinematics.fallLine(track: bundle.track))
        let mirrored = MirroredTurnComparator.mirror(strongPose, across: plane, mirrorMap: mirrorMap)
        let placed = mirrored.translated(by: MirroredTurnComparator.overlayOffset(live: live, ghost: mirrored))
        return LaneState(role: .ghost, pose: placed, provenance: .weakest(ghostProvenance, sample.state), label: "Mirrored \(pair.strong.id)")
    }

    func thirdLaneState(live: SkeletonPose?) -> LaneState? {
        guard let live, showThirdLane, let lane = thirdLane else { return nil }
        // Same offset from clip start, unless both sides have a matching turn to lock onto.
        var t = lane.timeline.startSeconds + (currentTime - timeline.startSeconds)
        if let pair = turnPair, pair.weak.contains(currentTime),
           let match = Self.matchingTurn(for: pair.weak, among: bundle.turns.turns, in: lane.turns) {
            t = MirroredTurnComparator.phaseLockedTime(currentTime, from: pair.weak, to: match)
        }
        let sample = lane.track.sample(timeline: lane.timeline, at: t, interpolate: isPlaying)
        guard let pose = sample.pose else { return nil }
        // Side by side across the fall line, so it never hides the live skier.
        let lateral = simd_normalize(simd_cross(SceneAxes.up, travelDirection))
        let offset = live.positions[0] + lateral * 1.4 - pose.positions[0]
        return LaneState(role: .third, pose: pose.translated(by: offset), provenance: .weakest(lane.kind.provenance, sample.state), label: lane.kind.badge)
    }

    /// The reference turn in the same direction at the same position among
    /// that direction's turns. Nil when the reference has no such turn, so
    /// the lane falls back to the plain time offset.
    static func matchingTurn(for turn: TurnEvent, among own: [TurnEvent], in other: [TurnEvent]) -> TurnEvent? {
        let sameDir = other.filter { $0.dir == turn.dir }
        guard let rank = own.filter({ $0.dir == turn.dir }).firstIndex(where: { $0.id == turn.id }),
              rank < sameDir.count
        else { return nil }
        return sameDir[rank]
    }

    /// Nil when the track has no hip and shoulder joints. A nil reading with
    /// an unavailable state means this frame has no pose.
    var separation: (reading: SeparationReading?, provenance: ProvenanceState)? {
        guard let roles else { return nil }
        let sample = liveSample()
        guard let pose = sample.pose else { return (nil, .unavailable) }
        let reading = SeparationMath.reading(pose: pose, roles: roles, travel: travelDirection)
        return (reading, reading == nil ? .unavailable : bundle.metricState(sample))
    }

    /// Fore/aft needs the slope pitch. Without it the reading is unavailable,
    /// not a flat-ground guess.
    var foreAft: (offset: Float?, provenance: ProvenanceState)? {
        guard let roles else { return nil }
        let sample = liveSample()
        let slope = bundle.slopeProfile
        guard let pose = sample.pose, let pitch = slope.pitchDeg(at: currentTime) else { return (nil, .unavailable) }
        let value = ForeAftMath.offsetM(pose: pose, roles: roles, travel: travelDirection, slopePitchDeg: Float(pitch))
        return (value, value == nil ? .unavailable : bundle.metricState(sample, extra: slope.provenance))
    }

    /// Where the camera looks: the skier, or the nearest frame that has a pose.
    var focusPoint: SIMD3<Float> {
        if let pose = liveSample().pose { return pose.positions[0] }
        let track = bundle.track
        let f = currentFrame
        for d in 0..<track.frameCount {
            if f + d < track.frameCount, track.isDrawable(f + d) { return track.rootPosition(frame: f + d) }
            if f - d >= 0, track.isDrawable(f - d) { return track.rootPosition(frame: f - d) }
        }
        return sceneCenter
    }

    func cameraPose() -> CameraPose {
        CameraPresetMath.pose(
            for: preset,
            focus: focusPoint,
            travel: travelDirection,
            sceneCenter: sceneCenter,
            sceneRadius: sceneRadius,
            zoom: zoom,
            orbitYawDeg: atlasYawDeg
        )
    }
}

// MARK: - Video

/// Wraps AVPlayer with zero-tolerance seeks that coalesce during fast scrubs.
@MainActor
final class VideoController {
    let player = AVPlayer()
    var onTime: ((Double) -> Void)?
    var onEnded: (() -> Void)?
    private var observer: Any?
    private var endObserver: NSObjectProtocol?
    private var seeking = false
    private var pending: CMTime?

    init() {
        player.actionAtItemEnd = .pause
        let interval = CMTime(value: 1, timescale: 120)
        observer = player.addPeriodicTimeObserver(forInterval: interval, queue: .main) { [weak self] time in
            MainActor.assumeIsolated { self?.onTime?(time.seconds) }
        }
    }

    func load(url: URL, muted: Bool) {
        let item = AVPlayerItem(url: url)
        player.replaceCurrentItem(with: item)
        player.isMuted = muted
        if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
        endObserver = NotificationCenter.default.addObserver(forName: AVPlayerItem.didPlayToEndTimeNotification, object: item, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.onEnded?() }
        }
    }

    func unload() {
        player.pause()
        player.replaceCurrentItem(with: nil)
    }

    func play(rate: Float) { player.rate = rate }
    func pause() { player.pause() }

    func seekExact(_ time: CMTime) {
        guard player.currentItem != nil else { return }
        if seeking {
            pending = time
            return
        }
        seeking = true
        player.seek(to: time, toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                self.seeking = false
                if let next = self.pending {
                    self.pending = nil
                    self.seekExact(next)
                }
            }
        }
    }
}
