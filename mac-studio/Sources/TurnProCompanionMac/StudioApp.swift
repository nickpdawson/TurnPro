import AppKit
import SwiftUI
import TurnProCompanionCore

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Launched from `swift run` there is no app bundle; make it a normal
        // foreground app with a Dock icon and menu bar.
        NSApp.setActivationPolicy(.regular)
        NSApp.activate()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    /// Set once the window appears, so unpacked archives are removed on quit.
    weak var studio: StudioModel?

    func applicationWillTerminate(_ notification: Notification) {
        studio?.removeTempDirs()
    }
}

@main
struct TurnProCompanionStudioApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var model = StudioModel()
    @State private var server = ServerModel()

    var body: some Scene {
        WindowGroup("TurnPro Companion Studio") {
            StudioView(model: model, server: server)
                .frame(minWidth: 1100, minHeight: 700)
                .onAppear { delegate.studio = model }
        }
        .commands {
            CommandGroup(after: .newItem) {
                Button("Open bundle…") { StudioView.openBundle(model) }.keyboardShortcut("o")
                Button("Open video…") { StudioView.openVideo(model) }.keyboardShortcut("o", modifiers: [.command, .shift])
                Button("Load reference clip…") { StudioView.openReference(model) }
                Button("Open synthetic demo") { model.loadDemo() }
                Divider()
                Button("Round-trip server…") { model.showServerSheet = true }.keyboardShortcut("k")
            }
        }
    }
}

struct StudioView: View {
    @Bindable var model: StudioModel
    let server: ServerModel
    @FocusState private var focused: Bool
    @State private var dropTargeted = false

    var body: some View {
        VStack(spacing: 0) {
            HSplitView {
                VideoPane(model: model) { Self.openVideo(model) }
                    .frame(minWidth: 380)
                ViewportPane(model: model)
                    .frame(minWidth: 380)
            }
            Divider()
            TimelineStrip(model: model)
        }
        .toolbar { toolbar }
        .navigationSubtitle(subtitle)
        .focusable()
        .focusEffectDisabled()
        .focused($focused)
        .onAppear { focused = true }
        .onKeyPress(.space) { model.togglePlay(); return .handled }
        .onKeyPress(.leftArrow) { model.step(by: -1); return .handled }
        .onKeyPress(.rightArrow) { model.step(by: 1); return .handled }
        .onKeyPress(characters: CharacterSet(charactersIn: "1234")) { press in
            guard let n = Int(press.characters), let preset = StudioCameraPreset(rawValue: n) else { return .ignored }
            model.preset = preset
            return .handled
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard let url = urls.first else { return false }
            Task { await model.open(url) }
            focused = true
            return true
        } isTargeted: { dropTargeted = $0 }
        .overlay {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8, 6]))
                    .padding(6)
                    .allowsHitTesting(false)
            }
        }
        .sheet(isPresented: $model.showServerSheet, onDismiss: { focused = true }) {
            ServerPanel(server: server, studio: model)
        }
        .alert("Could not open", isPresented: Binding(get: { model.errorMessage != nil }, set: { if !$0 { model.errorMessage = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(model.errorMessage ?? "")
        }
        .popover(isPresented: $model.showWarnings, arrowEdge: .top) {
            warningsList
        }
    }

    private var subtitle: String {
        let b = model.bundle
        return b.isSynthetic ? "Synthetic demo · simulated data" : b.manifest.clipID
    }

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .navigation) {
            Button { Self.openBundle(model) } label: { Label("Open", systemImage: "folder") }
                .help("Open an outboard_scene bundle, manifest.json or .zip")
        }
        ToolbarItem(placement: .principal) {
            Picker("Camera", selection: $model.preset) {
                ForEach(StudioCameraPreset.allCases) { preset in
                    Text("\(preset.rawValue)  \(preset.title)").tag(preset)
                }
            }
            .pickerStyle(.segmented)
            .help("Keys 1-4")
        }
        ToolbarItemGroup(placement: .primaryAction) {
            if model.preset == .mirroredGhost, model.thirdLane != nil {
                Toggle(isOn: $model.showThirdLane) { Label("Third lane", systemImage: "person.3") }
                    .help("Show the simulated target or reference clip lane")
            }
            if !model.bundle.warnings.isEmpty {
                Button { model.showWarnings.toggle() } label: { Label("Notes", systemImage: "exclamationmark.bubble") }
                    .help("Bundle notes")
            }
            Button { model.showServerSheet = true } label: { Label("Server", systemImage: "server.rack") }
                .help("Send a clip to a round-trip server")
        }
    }

    private var warningsList: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Bundle notes").font(.headline)
            ForEach(Array(model.bundle.warnings.enumerated()), id: \.offset) { _, w in
                Text(w).font(.caption).frame(maxWidth: 380, alignment: .leading)
            }
        }
        .padding(12)
    }

    static func openBundle(_ model: StudioModel) {
        if let url = FilePicker.pick(types: [], directories: true) { Task { await model.open(url) } }
    }

    static func openVideo(_ model: StudioModel) {
        if let url = FilePicker.pick(types: ["mov", "mp4", "m4v"], directories: false) { Task { await model.open(url) } }
    }

    static func openReference(_ model: StudioModel) {
        if let url = FilePicker.pick(types: [], directories: true) { Task { await model.openReference(url) } }
    }
}
