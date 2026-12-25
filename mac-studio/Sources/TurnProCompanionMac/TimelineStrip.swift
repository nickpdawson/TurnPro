import SwiftUI
import TurnProCompanionCore

/// The one-clock strip: load curve, slope profile, turn pills and transport,
/// all reading and writing the same timeline.
struct TimelineStrip: View {
    @Bindable var model: StudioModel

    var body: some View {
        VStack(spacing: 6) {
            curveRow(title: "Load g25", state: model.bundle.display.imu, extra: alignmentBadge) {
                LoadCurve(model: model)
            }
            curveRow(title: "Slope pitch", state: model.bundle.slopeProfile.provenance, extra: nil) {
                SlopeCurve(model: model)
            }
            turnPills
            transport
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.bar)
    }

    private var alignmentBadge: AnyView? {
        let a = model.bundle.display.imuTimeAlignment
        guard a != model.bundle.display.imu else { return nil }
        return AnyView(ProvenanceBadge(state: a, prefix: "Sync"))
    }

    private func curveRow<Content: View>(title: String, state: ProvenanceState, extra: AnyView?, @ViewBuilder content: () -> Content) -> some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.caption.weight(.semibold))
                ProvenanceBadge(state: state)
                if let extra { extra }
            }
            .frame(width: 110, alignment: .leading)
            content()
                .frame(height: 44)
                .contentShape(Rectangle())
        }
    }

    private var turnPills: some View {
        HStack(spacing: 8) {
            Text("Turns").font(.caption.weight(.semibold)).frame(width: 110, alignment: .leading)
            Picker("", selection: $model.jumpPhase) {
                ForEach(TurnPhase.allCases, id: \.self) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 230)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(model.bundle.turns.turns) { turn in
                        let active = model.currentTurn?.id == turn.id
                        Button {
                            model.jump(to: turn, phase: model.jumpPhase)
                        } label: {
                            HStack(spacing: 3) {
                                Text(turn.id).font(.caption.weight(.semibold))
                                if let dir = turn.dir { Text(dir.rawValue).font(.caption2).foregroundStyle(.secondary) }
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(active ? Color.accentColor.opacity(0.25) : Color.secondary.opacity(0.12), in: Capsule())
                        }
                        .buttonStyle(.plain)
                        .help("Jump to \(turn.id) \(model.jumpPhase.title.lowercased())")
                    }
                }
            }
            ProvenanceBadge(state: model.bundle.display.turns)
        }
    }

    private var transport: some View {
        HStack(spacing: 10) {
            Button { model.step(by: -1) } label: { Image(systemName: "backward.frame") }
                .help("Previous frame (Left arrow)")
            Button { model.togglePlay() } label: { Image(systemName: model.isPlaying ? "pause.fill" : "play.fill") }
                .help("Play or pause (Space)")
            Button { model.step(by: 1) } label: { Image(systemName: "forward.frame") }
                .help("Next frame (Right arrow)")
            Picker("Speed", selection: Binding(get: { model.playbackRate }, set: { model.setPlaybackRate($0) })) {
                Text("¼×").tag(0.25)
                Text("½×").tag(0.5)
                Text("1×").tag(1.0)
            }
            .pickerStyle(.segmented)
            .frame(width: 120)
            .labelsHidden()
            Toggle(isOn: Binding(get: { !model.isMuted }, set: { model.setMuted(!$0) })) {
                Image(systemName: model.isMuted ? "speaker.slash" : "speaker.wave.2")
            }
            .toggleStyle(.button)
            .help("Sound is off by default")
            Spacer()
            Text(String(format: "%.3f s", model.currentTime)).monospacedDigit()
            Text("frame \(model.currentFrame + 1) / \(model.timeline.frameCount)")
                .monospacedDigit()
                .foregroundStyle(.secondary)
            HStack(spacing: 4) {
                Text("Per-ski force").font(.caption)
                ProvenanceBadge(state: model.bundle.display.perSkiForce)
            }
            HStack(spacing: 4) {
                Text("Coaching").font(.caption)
                ProvenanceBadge(state: model.bundle.display.coaching)
            }
        }
        .buttonStyle(.borderless)
    }
}

/// Shared x-axis mapping and scrub handling for the curve rows.
private struct TimeAxis {
    let start: Double
    let end: Double
    let width: CGFloat

    func x(_ t: Double) -> CGFloat { CGFloat((t - start) / max(end - start, 1e-9)) * width }
    func t(_ x: CGFloat) -> Double { start + Double(min(max(x / max(width, 1), 0), 1)) * (end - start) }
}

private struct ScrubModifier: ViewModifier {
    let model: StudioModel
    let width: CGFloat

    func body(content: Content) -> some View {
        content.gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { value in
                    if model.isPlaying { model.pause() }
                    let axis = TimeAxis(start: model.timeline.startSeconds, end: model.timeline.lastFrameSeconds, width: width)
                    model.seek(to: axis.t(value.location.x))
                }
        )
    }
}

private struct LoadCurve: View {
    let model: StudioModel

    var body: some View {
        GeometryReader { geo in
            let axis = TimeAxis(start: model.timeline.startSeconds, end: model.timeline.lastFrameSeconds, width: geo.size.width)
            let imu = model.bundle.imu
            let buckets = CurveSampler.minMaxBuckets(time: imu.timeS, values: imu.g25, start: axis.start, end: axis.end, buckets: max(Int(geo.size.width / 2), 1))
            let lo = min(imu.g25.min() ?? 0, 0.5)
            let hi = max(imu.g25.max() ?? 2, lo + 0.1)
            Canvas { ctx, size in
                func y(_ g: Double) -> CGFloat { size.height - CGFloat((g - lo) / (hi - lo)) * size.height }
                for turn in model.bundle.turns.turns {
                    let rect = CGRect(x: axis.x(turn.startS), y: 0, width: axis.x(turn.endS) - axis.x(turn.startS), height: size.height)
                    ctx.fill(Path(rect), with: .color(turn.dir == .left ? .blue.opacity(0.06) : .orange.opacity(0.06)))
                    ctx.stroke(Path { p in
                        p.move(to: CGPoint(x: axis.x(turn.apexS), y: 0))
                        p.addLine(to: CGPoint(x: axis.x(turn.apexS), y: size.height))
                    }, with: .color(.secondary.opacity(0.3)), style: StrokeStyle(lineWidth: 0.5, dash: [2, 2]))
                }
                ctx.stroke(Path { p in
                    p.move(to: CGPoint(x: 0, y: y(1)))
                    p.addLine(to: CGPoint(x: size.width, y: y(1)))
                }, with: .color(.secondary.opacity(0.25)), lineWidth: 0.5)
                var path = Path()
                for b in buckets {
                    let x = axis.x((b.startS + b.endS) / 2)
                    path.move(to: CGPoint(x: x, y: y(b.min)))
                    path.addLine(to: CGPoint(x: x, y: y(b.max) - 0.5))
                }
                ctx.stroke(path, with: .color(.green.opacity(0.9)), lineWidth: 1.5)
                drawPlayhead(ctx, axis: axis, time: model.currentTime, height: size.height)
            }
            .modifier(ScrubModifier(model: model, width: geo.size.width))
        }
    }
}

private struct SlopeCurve: View {
    let model: StudioModel

    var body: some View {
        GeometryReader { geo in
            let axis = TimeAxis(start: model.timeline.startSeconds, end: model.timeline.lastFrameSeconds, width: geo.size.width)
            let profile = model.bundle.slopeProfile
            let pitches = profile.steps.map(\.pitchDeg)
            let lo = (pitches.min() ?? 0) - 3
            let hi = max((pitches.max() ?? 45) + 3, lo + 1)
            Canvas { ctx, size in
                func y(_ d: Double) -> CGFloat { size.height - CGFloat((d - lo) / (hi - lo)) * size.height }
                if profile.provenance == .unavailable {
                    ctx.draw(Text("No slope pitch in this bundle").font(.caption2).foregroundStyle(.secondary), at: CGPoint(x: size.width / 2, y: size.height / 2))
                } else {
                    for step in profile.steps {
                        let rect = CGRect(x: axis.x(step.startS), y: y(step.pitchDeg), width: axis.x(step.endS) - axis.x(step.startS), height: size.height - y(step.pitchDeg))
                        ctx.fill(Path(rect), with: .color(.brown.opacity(0.35)))
                        ctx.draw(Text(String(format: "%.0f°", step.pitchDeg)).font(.system(size: 9)).foregroundStyle(.secondary),
                                 at: CGPoint(x: rect.midX, y: max(rect.minY - 6, 6)))
                    }
                }
                drawPlayhead(ctx, axis: axis, time: model.currentTime, height: size.height)
            }
            .modifier(ScrubModifier(model: model, width: geo.size.width))
        }
    }
}

private func drawPlayhead(_ ctx: GraphicsContext, axis: TimeAxis, time: Double, height: CGFloat) {
    let x = axis.x(time)
    ctx.stroke(Path { p in
        p.move(to: CGPoint(x: x, y: 0))
        p.addLine(to: CGPoint(x: x, y: height))
    }, with: .color(.accentColor), lineWidth: 1.5)
}
