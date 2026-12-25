import AppKit
import Observation
import SwiftUI
import TurnProCompanionCore

@MainActor
@Observable
final class ServerModel {
    static let urlDefaultsKey = "serverBaseURL"

    /// URL and token, kept bound to each other by origin (see `ServerSettings`).
    private(set) var settings: ServerSettings
    var health: HealthResponse?
    var status = ""
    private(set) var isBusy = false
    var videoURL: URL?
    var imuURL: URL?
    var boxesURL: URL?
    var demURL: URL?
    var clipID = ""
    private(set) var job: JobRecord?
    /// The server and token the current job was submitted with. Polling,
    /// download and cancel always go there, whatever the form shows now.
    private(set) var jobServer: ServerConfiguration?
    var errorMessage: String?

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var runID = 0

    init(tokens: TokenStore = KeychainTokenStore()) {
        let saved = UserDefaults.standard.string(forKey: Self.urlDefaultsKey) ?? ServerConfiguration.defaultBaseURL.absoluteString
        settings = ServerSettings(urlText: saved, store: tokens)
    }

    /// Editing the URL to another origin reloads that origin's token.
    var urlText: String {
        get { settings.urlText }
        set { settings.setURLText(newValue) }
    }

    var tokenText: String {
        get { settings.token.value }
        set { settings.setTokenText(newValue) }
    }

    var tokenSaved: Bool { settings.tokenSaved }
    var configuration: ServerConfiguration? { settings.configuration }

    var canResume: Bool {
        guard let job, jobServer != nil else { return false }
        return !isBusy && !job.status.isTerminal
    }

    func saveSettings() {
        guard let url = settings.parsedURL else {
            errorMessage = OutboardAPIError.invalidBaseURL(urlText).errorDescription
            return
        }
        UserDefaults.standard.set(url.absoluteString, forKey: Self.urlDefaultsKey)
        do {
            try settings.saveToken()
        } catch TokenStoreError.originMismatch {
            errorMessage = "The token was entered for another server. Enter it again for this one."
        } catch {
            errorMessage = "Could not store the token in the Keychain."
        }
    }

    func forgetToken() {
        do {
            try settings.forgetToken()
        } catch {
            errorMessage = "Could not remove the token from the Keychain."
        }
    }

    func checkHealth() {
        guard !isBusy else { return }
        guard let configuration else { errorMessage = OutboardAPIError.invalidBaseURL(urlText).errorDescription; return }
        run { [weak self] in
            let h = try await OutboardAPIClient(configuration: configuration).health()
            self?.health = h
            self?.status = "Server \(h.status)."
        }
    }

    func submit() {
        guard !isBusy else { return }
        guard let configuration else { errorMessage = OutboardAPIError.invalidBaseURL(urlText).errorDescription; return }
        guard let videoURL else { errorMessage = "Choose a video first."; return }
        let metadata = JobMetadata(clipID: clipID.isEmpty ? nil : clipID)
        let imu = imuURL, boxes = boxesURL, dem = demURL
        job = nil
        jobServer = configuration
        run { [weak self] in
            let client = OutboardAPIClient(configuration: configuration)
            self?.status = "Uploading…"
            let created = try await client.createJob(video: videoURL, metadata: metadata, imuBundle: imu, boxes: boxes, lidarDEM: dem)
            self?.job = JobRecord(jobID: created.jobID, status: created.status)
            self?.status = "Job \(created.jobID) \(created.status.rawValue)."
            try await self?.poll(id: created.jobID, client: client)
        }
        // After run(), which clears errorMessage, so a Keychain failure stays visible.
        saveSettings()
    }

    /// Picks up polling for the current job after a stop or an error.
    func resumePolling() {
        guard canResume, let job, let jobServer else { return }
        let id = job.jobID
        run { [weak self] in
            try await self?.poll(id: id, client: OutboardAPIClient(configuration: jobServer))
        }
    }

    private func poll(id: String, client: OutboardAPIClient) async throws {
        // Updates are awaited in order on the main actor, so an older status
        // can never land after the final one.
        let final = try await client.pollUntilTerminal(id: id, onUpdate: { [weak self] record in
            await MainActor.run {
                guard !Task.isCancelled, let self else { return }
                self.job = record
                self.status = "\(record.status.rawValue.capitalized)\(record.stage.map { " · \($0)" } ?? "")"
            }
        })
        try Task.checkCancellation()
        job = final
        switch final.status {
        case .succeeded:
            status = "Done. Download the scene to open it."
        case .failed:
            status = "Job failed."
            errorMessage = final.error ?? "The server reported a failure."
        case .cancelled:
            status = "Job cancelled."
        default:
            break
        }
    }

    func downloadAndOpen(studio: StudioModel) {
        guard !isBusy, let jobServer, let job else { return }
        guard let scene = job.artifact(kind: "outboard_scene") else {
            errorMessage = "This job has no outboard_scene artifact."
            return
        }
        let diorama = job.artifact(kind: "diorama_usdz")
        let serverProvenance = job.provenance
        run { [weak self] in
            let client = OutboardAPIClient(configuration: jobServer)
            let dir = try Self.jobsDirectory().appendingPathComponent(job.jobID, isDirectory: true)
            self?.status = "Downloading \(scene.name)…"
            let zip = try await client.downloadArtifact(jobID: job.jobID, artifact: scene, to: dir)
            var plinth: URL?
            if let diorama {
                self?.status = "Downloading \(diorama.name)…"
                plinth = try await client.downloadArtifact(jobID: job.jobID, artifact: diorama, to: dir)
            }
            try Task.checkCancellation()
            guard await studio.open(zip, serverProvenance: serverProvenance) else {
                // Show the failure here; the studio alert would sit behind this sheet.
                self?.errorMessage = studio.errorMessage
                studio.errorMessage = nil
                self?.status = ""
                return
            }
            if let plinth, studio.bundle.terrainPlinthURL == nil { studio.setTerrainPlinth(plinth) }
            self?.status = "Opened \(job.jobID)."
        }
    }

    func cancel() {
        runID += 1
        task?.cancel()
        task = nil
        isBusy = false
        guard let jobServer, let job, !job.status.isTerminal else { status = "Stopped."; return }
        let id = job.jobID
        status = "Cancelling \(id)…"
        let stamp = runID
        Task { [weak self] in
            let message: String
            do {
                try await OutboardAPIClient(configuration: jobServer).deleteJob(id: id)
                message = "Cancelled \(id)."
            } catch {
                message = "Stopped waiting. The server did not confirm the cancel."
            }
            // A newer action owns the status line now.
            guard let self, self.runID == stamp else { return }
            self.status = message
        }
    }

    private func run(_ work: @escaping @MainActor () async throws -> Void) {
        task?.cancel()
        runID += 1
        let id = runID
        isBusy = true
        errorMessage = nil
        task = Task { @MainActor [weak self] in
            do {
                try await work()
            } catch is CancellationError {
                if self?.runID == id { self?.status = "Stopped." }
            } catch {
                if self?.runID == id {
                    self?.errorMessage = (error as? LocalizedError)?.errorDescription ?? "\(error)"
                    self?.status = ""
                }
            }
            if self?.runID == id { self?.isBusy = false }
        }
    }

    static func jobsDirectory() throws -> URL {
        let base = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        return base.appendingPathComponent("TurnPro Companion Studio/Jobs", isDirectory: true)
    }
}

struct ServerPanel: View {
    @Bindable var server: ServerModel
    let studio: StudioModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Round-trip server").font(.title3.weight(.semibold))
            Form {
                Section("Server") {
                    TextField("URL", text: $server.urlText, prompt: Text(ServerConfiguration.defaultBaseURL.absoluteString))
                    SecureField("Bearer token (optional)", text: $server.tokenText)
                    HStack {
                        Button("Save") { server.saveSettings() }
                        Button("Forget token") { server.forgetToken() }.disabled(!server.tokenSaved)
                        Button("Check server") { server.checkHealth() }.disabled(server.isBusy)
                        Spacer()
                        if server.tokenSaved {
                            Label("Token in Keychain", systemImage: "key").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    if server.configuration?.sendsTokenInClear == true {
                        Label("This server uses plain http. The token will cross the network unencrypted. Use https or a loopback tunnel.", systemImage: "exclamationmark.triangle")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                    if let h = server.health {
                        Text("\(h.engine ?? "engine") \(h.engineVersion ?? "") · \(h.device ?? "?") · queue \(h.queueDepth.map(String.init) ?? "?")")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                Section("Inputs") {
                    fileRow("Video", url: server.videoURL, types: ["mov", "mp4", "m4v"]) { server.videoURL = $0 }
                    fileRow("IMU bundle (optional)", url: server.imuURL, types: ["json", "zip"]) { server.imuURL = $0 }
                    fileRow("Person boxes, boxes/1.0 (optional)", url: server.boxesURL, types: ["json"]) { server.boxesURL = $0 }
                    fileRow("LiDAR DEM GeoTIFF (optional)", url: server.demURL, types: ["tif", "tiff"]) { server.demURL = $0 }
                    TextField("Clip ID (optional)", text: $server.clipID)
                    Text("Exports are silent. Audio is never requested.").font(.caption).foregroundStyle(.secondary)
                }
                Section("Job") {
                    HStack {
                        Button("Submit") { server.submit() }
                            .disabled(server.isBusy || server.videoURL == nil)
                        Button("Cancel") { server.cancel() }.disabled(!server.isBusy)
                        Button("Download and open") { server.downloadAndOpen(studio: studio) }
                            .disabled(server.isBusy || server.job?.status != .succeeded)
                        if server.canResume {
                            Button("Resume") { server.resumePolling() }
                        }
                        if server.isBusy { ProgressView().controlSize(.small) }
                    }
                    if let job = server.job {
                        if let p = job.progress { ProgressView(value: p) }
                        if let prov = job.provenance {
                            HStack(spacing: 4) {
                                ProvenanceBadge(state: prov.imu, prefix: "IMU")
                                ProvenanceBadge(state: prov.lidar, prefix: "LiDAR")
                                // Same ceiling the studio applies when it opens the scene.
                                ProvenanceBadge(state: .weakest(prov.pose3D, OutboardSceneBundle.pose3DCeiling), prefix: "Pose")
                                ProvenanceBadge(state: FourStateProvenance.perSkiForceDisplayState(claimed: prov.perSkiForce), prefix: "Per-ski")
                            }
                        }
                        ForEach(job.artifacts ?? []) { a in
                            Text("\(a.name)\(a.sizeBytes.map { "  \(ByteCountFormatter.string(fromByteCount: Int64($0), countStyle: .file))" } ?? "")")
                                .font(.caption.monospaced())
                        }
                    }
                    if !server.status.isEmpty { Text(server.status).font(.caption) }
                    if let e = server.errorMessage { Text(e).font(.caption).foregroundStyle(.red) }
                }
            }
            .formStyle(.grouped)
            HStack {
                Spacer()
                Button("Close") { dismiss() }.keyboardShortcut(.cancelAction)
            }
        }
        .padding(16)
        .frame(width: 560, height: 640)
    }

    private func fileRow(_ title: String, url: URL?, types: [String], set: @escaping (URL?) -> Void) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(url?.lastPathComponent ?? "None").foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            Button("Choose…") { if let u = FilePicker.pick(types: types, directories: false) { set(u) } }
            if url != nil { Button("Clear") { set(nil) } }
        }
    }
}

@MainActor
enum FilePicker {
    static func pick(types: [String], directories: Bool) -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = directories
        panel.allowsMultipleSelection = false
        if !types.isEmpty {
            panel.allowedContentTypes = types.compactMap { .init(filenameExtension: $0) }
        }
        return panel.runModal() == .OK ? panel.url : nil
    }
}
