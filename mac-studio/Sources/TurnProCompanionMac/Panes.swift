import AVKit
import RealityKit
import SwiftUI
import TurnProCompanionCore

// MARK: - Provenance badge

struct ProvenanceBadge: View {
    let state: ProvenanceState
    var prefix: String? = nil

    var body: some View {
        Text(prefix.map { "\($0) · \(state.badgeTitle)" } ?? state.badgeTitle)
            .font(.system(size: 10, weight: .medium))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .foregroundStyle(foreground)
            .background(background, in: Capsule())
            .overlay(Capsule().strokeBorder(foreground.opacity(0.35), lineWidth: 0.5))
            .help(help)
            .accessibilityLabel("\(prefix ?? "") \(state.badgeTitle)")
    }

    private var foreground: Color {
        switch state {
        case .measured: .green
        case .estimated: .blue
        case .interpreted: .purple
        case .simulated: .orange
        case .unavailable: .secondary
        }
    }

    private var background: Color { foreground.opacity(0.12) }

    private var help: String {
        switch state {
        case .measured: "Recorded by a sensor."
        case .estimated: "Computed from video, terrain data or a model. Treat as approximate."
        case .interpreted: "A coaching read on top of the data."
        case .simulated: "Generated, not recorded."
        case .unavailable: "Not available from this recording."
        }
    }
}

// MARK: - Video

struct PlayerView: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .none
        view.videoGravity = .resizeAspect
        view.player = player
        return view
    }

    func updateNSView(_ view: AVPlayerView, context: Context) {
        if view.player !== player { view.player = player }
    }
}

struct VideoPane: View {
    @Bindable var model: StudioModel
    let openVideo: () -> Void

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.black
            if model.hasVideo {
                PlayerView(player: model.video.player)
            } else {
                VStack(spacing: 10) {
                    Image(systemName: "film")
                        .font(.system(size: 34, weight: .light))
                        .foregroundStyle(.secondary)
                    Text(model.bundle.isSynthetic ? "Synthetic demo. No video." : "No video in this bundle.")
                        .foregroundStyle(.secondary)
                    Button("Open video…", action: openVideo)
                    Text("Or drop a .mov or .mp4 here.")
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            HStack(spacing: 6) {
                Text("Video")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.white.opacity(0.8))
                ProvenanceBadge(state: model.timeline.sourceState, prefix: "Clock")
            }
            .padding(8)
        }
    }
}

// MARK: - Viewport

struct ViewportPane: View {
    @Bindable var model: StudioModel
    @State private var controller = SceneController()
    @State private var dragStartYaw: Float = 0
    @State private var magnifyStart: Float = 1

    var body: some View {
        ZStack(alignment: .topLeading) {
            RealityView { content in
                content.add(controller.world)
                controller.apply(model: model)
            } update: { _ in
                controller.apply(model: model)
            }
            .background(Color(white: 0.12))
            .gesture(
                DragGesture()
                    .onChanged { value in
                        guard model.preset == .mountainAtlas else { return }
                        model.atlasYawDeg = dragStartYaw + Float(value.translation.width) * 0.4
                    }
                    .onEnded { _ in dragStartYaw = model.atlasYawDeg }
            )
            .simultaneousGesture(
                MagnifyGesture()
                    .onChanged { value in model.zoom = min(max(magnifyStart / Float(value.magnification), 0.3), 4) }
                    .onEnded { _ in magnifyStart = model.zoom }
            )
            overlay
                .padding(10)
        }
    }

    @ViewBuilder
    private var overlay: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Text(model.preset.title).font(.headline)
                ProvenanceBadge(state: model.liveSample().state, prefix: "3D pose")
            }
            Text(model.preset.caption).font(.caption).foregroundStyle(.secondary)
            readout
        }
        .padding(8)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 8))
    }

    @ViewBuilder
    private var readout: some View {
        switch model.preset {
        case .overheadSeparation:
            if let sep = model.separation {
                HStack(spacing: 6) {
                    if let s = sep.reading {
                        Text("Separation \(Int(s.separationDeg.rounded()))°  ·  Hips \(Int(s.hipCounterRotationDeg.rounded()))°")
                            .monospacedDigit()
                    } else {
                        Text("No pose on this frame.")
                    }
                    ProvenanceBadge(state: sep.provenance)
                }
                Text("Red: hips. Blue: shoulders.").font(.caption2).foregroundStyle(.secondary)
                bonesNote
            } else {
                Text("Hip and shoulder joints not found in this track.").font(.caption)
            }
        case .sideOn90:
            if let fa = model.foreAft {
                HStack(spacing: 6) {
                    if let offset = fa.offset {
                        Text(String(format: "Centre of mass %+.0f cm %@", offset * 100, offset >= 0 ? "ahead" : "behind"))
                            .monospacedDigit()
                    } else if model.liveSample().pose == nil {
                        Text("No pose on this frame.")
                    } else {
                        Text("Fore/aft needs slope pitch.")
                    }
                    ProvenanceBadge(state: fa.provenance)
                }
                Text("Yellow line: plumb from the centre of mass.").font(.caption2).foregroundStyle(.secondary)
                bonesNote
            }
        case .mirroredGhost:
            ghostReadout
        case .mountainAtlas:
            HStack(spacing: 6) {
                Text("Drag to orbit. Pinch to zoom.").font(.caption)
                ProvenanceBadge(state: model.bundle.display.lidar, prefix: "Terrain")
            }
        }
    }

    @ViewBuilder
    private var bonesNote: some View {
        if model.bundle.track.restSource == .guessed {
            Text("Bone lengths are guessed, so this reading is Interpreted.").font(.caption2).foregroundStyle(.orange)
        }
    }

    @ViewBuilder
    private var ghostReadout: some View {
        if let pair = model.turnPair {
            HStack(spacing: 6) {
                Circle().fill(Color(nsColor: LaneStyle.color(.ghost))).frame(width: 8, height: 8)
                Text("Mirrored \(pair.strong.id) on \(pair.weak.id)")
                ProvenanceBadge(state: model.ghostProvenance)
            }
            if let lane = model.thirdLane, model.showThirdLane {
                HStack(spacing: 6) {
                    Circle().fill(Color(nsColor: LaneStyle.color(.third))).frame(width: 8, height: 8)
                    Text(lane.kind.badge).font(.caption.weight(.bold))
                    ProvenanceBadge(state: lane.kind.provenance)
                }
            }
            if !pair.weak.contains(model.currentTime) {
                Button("Go to \(pair.weak.id) to compare") { model.jump(to: pair.weak, phase: .transition) }
                    .controlSize(.small)
            }
        } else {
            Text("Needs one left and one right turn with peak g.").font(.caption)
        }
    }
}
