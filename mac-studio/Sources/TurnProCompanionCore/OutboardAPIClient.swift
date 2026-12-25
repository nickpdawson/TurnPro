import CryptoKit
import Foundation

// Client for docs/outboard_api_v1.md. The server address and token always
// come from the user; nothing here has a built-in host other than loopback.

// MARK: - Wire models

public struct HealthResponse: Codable, Sendable, Equatable {
    public var status: String
    public var apiVersion: String?
    public var engine: String?
    public var engineVersion: String?
    public var device: String?
    public var gemxAvailable: Bool?
    public var somaAvailable: Bool?
    public var queueDepth: Int?

    enum CodingKeys: String, CodingKey {
        case status, engine, device
        case apiVersion = "api_version"
        case engineVersion = "engine_version"
        case gemxAvailable = "gemx_available"
        case somaAvailable = "soma_available"
        case queueDepth = "queue_depth"
    }
}

public struct JobMetadata: Codable, Sendable, Equatable {
    public var clipID: String?
    public var requestedOutputs: [String]
    public var cameraPresets: [String]
    public var includeAudio: Bool
    public var skierLevel: String?
    public var clientVersion: String

    enum CodingKeys: String, CodingKey {
        case clipID = "clip_id"
        case requestedOutputs = "requested_outputs"
        case cameraPresets = "camera_presets"
        case includeAudio = "include_audio"
        case skierLevel = "skier_level"
        case clientVersion = "client_version"
    }

    public static let clientVersionString = "mac-studio/0.1.0"

    public init(
        clipID: String? = nil,
        requestedOutputs: [String] = ["outboard_scene", "diorama_usdz"],
        cameraPresets: [String] = ["overhead", "side90", "mirrored_ghost"],
        includeAudio: Bool = false,
        skierLevel: String? = nil,
        clientVersion: String = Self.clientVersionString
    ) {
        self.clipID = clipID
        self.requestedOutputs = requestedOutputs
        self.cameraPresets = cameraPresets
        self.includeAudio = includeAudio
        self.skierLevel = skierLevel
        self.clientVersion = clientVersion
    }
}

public enum JobStatus: Sendable, Equatable, Codable {
    case queued, running, succeeded, failed, cancelled
    case unknown(String)

    public init(rawValue: String) {
        switch rawValue {
        case "queued": self = .queued
        case "running": self = .running
        case "succeeded": self = .succeeded
        case "failed": self = .failed
        case "cancelled": self = .cancelled
        default: self = .unknown(rawValue)
        }
    }

    public var rawValue: String {
        switch self {
        case .queued: "queued"
        case .running: "running"
        case .succeeded: "succeeded"
        case .failed: "failed"
        case .cancelled: "cancelled"
        case .unknown(let s): s
        }
    }

    public var isTerminal: Bool {
        switch self {
        case .succeeded, .failed, .cancelled: true
        default: false
        }
    }

    public init(from decoder: Decoder) throws {
        self.init(rawValue: try decoder.singleValueContainer().decode(String.self))
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(rawValue)
    }
}

public struct JobCreated: Codable, Sendable, Equatable {
    public var jobID: String
    public var status: JobStatus
    public var createdAt: String?
    public var pollURL: String?

    enum CodingKeys: String, CodingKey {
        case status
        case jobID = "job_id"
        case createdAt = "created_at"
        case pollURL = "poll_url"
    }
}

public struct JobArtifact: Codable, Sendable, Equatable, Identifiable {
    public var name: String
    public var kind: String?
    public var contentType: String?
    public var sizeBytes: Int?
    public var sha256: String?
    public var url: String?

    public var id: String { name }

    enum CodingKeys: String, CodingKey {
        case name, kind, sha256, url
        case contentType = "content_type"
        case sizeBytes = "size_bytes"
    }

    public init(name: String, kind: String? = nil, contentType: String? = nil, sizeBytes: Int? = nil, sha256: String? = nil, url: String? = nil) {
        self.name = name
        self.kind = kind
        self.contentType = contentType
        self.sizeBytes = sizeBytes
        self.sha256 = sha256
        self.url = url
    }
}

public struct JobRecord: Codable, Sendable, Equatable {
    public var jobID: String
    public var clipID: String?
    public var status: JobStatus
    public var stage: String?
    public var progress: Double?
    public var createdAt: String?
    public var startedAt: String?
    public var finishedAt: String?
    public var error: String?
    public var provenance: ManifestProvenance?
    public var artifacts: [JobArtifact]?

    enum CodingKeys: String, CodingKey {
        case status, stage, progress, error, provenance, artifacts
        case jobID = "job_id"
        case clipID = "clip_id"
        case createdAt = "created_at"
        case startedAt = "started_at"
        case finishedAt = "finished_at"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        jobID = try c.decode(String.self, forKey: .jobID)
        clipID = try c.decodeIfPresent(String.self, forKey: .clipID)
        status = try c.decode(JobStatus.self, forKey: .status)
        stage = try c.decodeIfPresent(String.self, forKey: .stage)
        progress = try c.decodeIfPresent(Double.self, forKey: .progress).map { $0.isFinite ? min(max($0, 0), 1) : 0 }
        createdAt = try c.decodeIfPresent(String.self, forKey: .createdAt)
        startedAt = try c.decodeIfPresent(String.self, forKey: .startedAt)
        finishedAt = try c.decodeIfPresent(String.self, forKey: .finishedAt)
        // `error` may be a string or a structured object; keep a readable string either way.
        if let s = try? c.decodeIfPresent(String.self, forKey: .error) {
            error = s
        } else if c.contains(.error), (try? c.decodeNil(forKey: .error)) == false {
            error = "server reported an error"
        } else {
            error = nil
        }
        provenance = try c.decodeIfPresent(ManifestProvenance.self, forKey: .provenance)
        artifacts = try c.decodeIfPresent([JobArtifact].self, forKey: .artifacts)
    }

    public init(jobID: String, status: JobStatus, progress: Double? = nil, error: String? = nil, provenance: ManifestProvenance? = nil, artifacts: [JobArtifact]? = nil) {
        self.jobID = jobID
        self.status = status
        self.progress = progress
        self.error = error
        self.provenance = provenance
        self.artifacts = artifacts
    }

    public func artifact(kind: String) -> JobArtifact? {
        artifacts?.first { $0.kind == kind } ?? artifacts?.first { $0.name.hasPrefix(kind) }
    }
}

// MARK: - Errors and configuration

public enum OutboardAPIError: Error, Equatable, Sendable, LocalizedError {
    case invalidBaseURL(String)
    case invalidJobID(String)
    case unsafeArtifact(String)
    case unauthorized
    case http(status: Int, message: String)
    case decode(String)
    case transport(String)
    case timedOut(lastStatus: String)
    case jobMismatch(expected: String, got: String)
    case checksumMismatch(String)
    case sizeMismatch(String)
    case missingFile(String)

    public var errorDescription: String? {
        switch self {
        case .invalidBaseURL(let s): "Server URL is not valid: \(s). Use http:// or https:// with a host."
        case .invalidJobID: "The server returned a job ID the studio will not use."
        case .unsafeArtifact(let n): "Refused artifact \(n): its name or URL points outside this job."
        case .unauthorized: "The server refused the token. Check the token in server settings."
        case .http(let code, let msg): "Server returned \(code). \(msg)"
        case .decode(let m): "Could not read the server response: \(m)"
        case .transport(let m): "Could not reach the server: \(m)"
        case .timedOut(let s): "Stopped waiting for the job (last status \(s))."
        case .jobMismatch: "The server answered for a different job."
        case .checksumMismatch(let n): "\(n) failed its checksum. It was discarded."
        case .sizeMismatch(let n): "\(n) is not the size the server reported. It was discarded."
        case .missingFile(let n): "Could not read \(n)."
        }
    }
}

public struct ServerConfiguration: Sendable, Equatable {
    public static let defaultBaseURL = URL(string: "http://127.0.0.1:8780")!

    public var baseURL: URL
    public var token: String?

    public init(baseURL: URL = Self.defaultBaseURL, token: String? = nil) {
        self.baseURL = baseURL
        self.token = token
    }

    /// Parses user input. Only http/https with a host, no credentials, query or fragment.
    public static func parseBaseURL(_ text: String) throws -> URL {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let comps = URLComponents(string: trimmed),
              let scheme = comps.scheme?.lowercased(), scheme == "http" || scheme == "https",
              let host = comps.host, !host.isEmpty,
              comps.user == nil, comps.password == nil,
              comps.query == nil, comps.fragment == nil,
              let url = comps.url
        else { throw OutboardAPIError.invalidBaseURL(trimmed) }
        return url
    }

    public var isLoopback: Bool {
        guard let host = baseURL.host?.lowercased() else { return false }
        return host == "localhost" || host == "127.0.0.1" || host == "::1" || host == "[::1]"
    }

    /// True when a token would cross the network in clear text.
    public var sendsTokenInClear: Bool {
        guard let token, !token.isEmpty else { return false }
        return baseURL.scheme?.lowercased() == "http" && !isLoopback
    }
}

// MARK: - Client

public struct OutboardAPIClient: Sendable {
    public var configuration: ServerConfiguration
    let session: URLSession

    public init(configuration: ServerConfiguration, session: URLSession = .shared) {
        self.configuration = configuration
        self.session = session
    }

    /// Job IDs go into URL paths, so they must be a plain token.
    public static func isValidJobID(_ id: String) -> Bool {
        guard !id.isEmpty, id.count <= 128 else { return false }
        return id.unicodeScalars.allSatisfy {
            ($0.isASCII && CharacterSet.alphanumerics.contains($0)) || $0 == "_" || $0 == "-"
        }
    }

    func basePath() -> String {
        var path = configuration.baseURL.path
        while path.hasSuffix("/") { path.removeLast() }
        return path
    }

    public func endpoint(_ suffix: String) throws -> URL {
        guard var comps = URLComponents(url: configuration.baseURL, resolvingAgainstBaseURL: false) else {
            throw OutboardAPIError.invalidBaseURL(configuration.baseURL.absoluteString)
        }
        comps.path = basePath() + suffix
        comps.query = nil
        comps.fragment = nil
        guard let url = comps.url else { throw OutboardAPIError.invalidBaseURL(configuration.baseURL.absoluteString) }
        return url
    }

    func request(_ url: URL, method: String = "GET", authorized: Bool = true) -> URLRequest {
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        req.setValue(JobMetadata.clientVersionString, forHTTPHeaderField: "User-Agent")
        if authorized, let token = configuration.token, !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return req
    }

    func check(_ response: URLResponse, data: Data?) throws {
        guard let http = response as? HTTPURLResponse else { throw OutboardAPIError.transport("no HTTP response") }
        guard (200..<300).contains(http.statusCode) else {
            if http.statusCode == 401 || http.statusCode == 403 { throw OutboardAPIError.unauthorized }
            throw OutboardAPIError.http(status: http.statusCode, message: Self.serverMessage(data))
        }
    }

    static func serverMessage(_ data: Data?) -> String {
        guard let data, !data.isEmpty else { return "" }
        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let d = obj["detail"] as? String { return String(d.prefix(300)) }
            if let d = obj["error"] as? String { return String(d.prefix(300)) }
        }
        return String((String(data: data, encoding: .utf8) ?? "").prefix(300))
    }

    /// A cancelled task surfaces as `CancellationError`, not as a network
    /// failure, so the UI can say "Stopped".
    static func transportError(_ error: Error) -> Error {
        if error is CancellationError { return error }
        if let u = error as? URLError, u.code == .cancelled { return CancellationError() }
        return OutboardAPIError.transport(error.localizedDescription)
    }

    func send(_ req: URLRequest) async throws -> Data {
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: req, delegate: RedirectGuard.shared)
        } catch {
            throw Self.transportError(error)
        }
        try check(response, data: data)
        return data
    }

    func decode<T: Decodable>(_ type: T.Type, _ data: Data) throws -> T {
        do {
            return try JSONDecoder().decode(T.self, from: data)
        } catch {
            throw OutboardAPIError.decode(String(describing: error))
        }
    }

    // MARK: Endpoints

    /// `GET /v1/health`. Sent without the token; the contract does not require it.
    public func health() async throws -> HealthResponse {
        try decode(HealthResponse.self, try await send(request(try endpoint("/v1/health"), authorized: false)))
    }

    /// `POST /v1/outboard/jobs` as multipart/form-data. The body streams from
    /// a temporary file so a 4K clip never sits in memory.
    public func createJob(
        video: URL,
        metadata: JobMetadata? = JobMetadata(),
        imuBundle: URL? = nil,
        boxes: URL? = nil,
        lidarDEM: URL? = nil
    ) async throws -> JobCreated {
        let form = try Self.jobForm(video: video, metadata: metadata, imuBundle: imuBundle, boxes: boxes, lidarDEM: lidarDEM)
        let bodyURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("turnpro-upload-\(UUID().uuidString).multipart")
        defer { try? FileManager.default.removeItem(at: bodyURL) }
        try form.write(to: bodyURL)

        var req = request(try endpoint("/v1/outboard/jobs"), method: "POST")
        req.setValue(form.contentTypeHeader, forHTTPHeaderField: "Content-Type")
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.upload(for: req, fromFile: bodyURL, delegate: RedirectGuard.shared)
        } catch {
            throw Self.transportError(error)
        }
        try check(response, data: data)
        let created = try decode(JobCreated.self, data)
        guard Self.isValidJobID(created.jobID) else { throw OutboardAPIError.invalidJobID(created.jobID) }
        return created
    }

    /// The multipart form for `POST /v1/outboard/jobs`, field names as in
    /// docs/outboard_api_v1.md.
    public static func jobForm(
        video: URL,
        metadata: JobMetadata?,
        imuBundle: URL?,
        boxes: URL?,
        lidarDEM: URL?
    ) throws -> MultipartFormBody {
        var form = MultipartFormBody()
        if let metadata {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            let json = String(data: try encoder.encode(metadata), encoding: .utf8) ?? "{}"
            form.addField(name: "metadata", value: json)
        }
        form.addFile(name: "video", fileURL: video, contentType: MultipartFormBody.contentType(for: video))
        if let imuBundle { form.addFile(name: "imu_bundle", fileURL: imuBundle, contentType: MultipartFormBody.contentType(for: imuBundle)) }
        if let boxes { form.addFile(name: "boxes", fileURL: boxes, contentType: "application/json") }
        if let lidarDEM { form.addFile(name: "lidar_dem", fileURL: lidarDEM, contentType: "image/tiff") }
        return form
    }

    /// `GET /v1/outboard/jobs/{job_id}`.
    public func job(id: String) async throws -> JobRecord {
        guard Self.isValidJobID(id) else { throw OutboardAPIError.invalidJobID(id) }
        let record = try decode(JobRecord.self, try await send(request(try endpoint("/v1/outboard/jobs/\(id)"))))
        guard record.jobID == id else { throw OutboardAPIError.jobMismatch(expected: id, got: record.jobID) }
        return record
    }

    /// `DELETE /v1/outboard/jobs/{job_id}`.
    public func deleteJob(id: String) async throws {
        guard Self.isValidJobID(id) else { throw OutboardAPIError.invalidJobID(id) }
        _ = try await send(request(try endpoint("/v1/outboard/jobs/\(id)"), method: "DELETE"))
    }

    /// Polls until the job reaches succeeded, failed or cancelled, or until
    /// `timeout`. `sleep` is injectable so tests run instantly.
    public func pollUntilTerminal(
        id: String,
        interval: Duration = .seconds(2),
        timeout: Duration = .seconds(3600),
        sleep: @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
        onUpdate: @Sendable (JobRecord) async -> Void = { _ in }
    ) async throws -> JobRecord {
        var waited: Duration = .zero
        var last = "unknown"
        while true {
            try Task.checkCancellation()
            let record = try await job(id: id)
            last = record.status.rawValue
            await onUpdate(record)
            if record.status.isTerminal { return record }
            guard waited + interval <= timeout else { throw OutboardAPIError.timedOut(lastStatus: last) }
            try await sleep(interval)
            waited += interval
        }
    }

    /// The only path an artifact may be fetched from.
    public func artifactURL(jobID: String, artifact: JobArtifact) throws -> URL {
        guard Self.isValidJobID(jobID) else { throw OutboardAPIError.invalidJobID(jobID) }
        guard PathSafety.isSafeFileName(artifact.name) else { throw OutboardAPIError.unsafeArtifact(artifact.name) }
        let suffix = "/v1/outboard/jobs/\(jobID)/artifacts/\(artifact.name)"
        let expected = try endpoint(suffix)
        if let raw = artifact.url {
            // The server may echo the path or a full URL; either must point at
            // this job on this server, so the token never goes elsewhere.
            guard let given = URL(string: raw, relativeTo: nil) else { throw OutboardAPIError.unsafeArtifact(artifact.name) }
            if given.scheme != nil || given.host != nil {
                guard given.scheme?.lowercased() == expected.scheme?.lowercased(),
                      given.host?.lowercased() == expected.host?.lowercased(),
                      given.port == expected.port,
                      given.path == expected.path,
                      given.query == nil
                else { throw OutboardAPIError.unsafeArtifact(artifact.name) }
            } else {
                guard raw == suffix || raw == basePath() + suffix else {
                    throw OutboardAPIError.unsafeArtifact(artifact.name)
                }
            }
        }
        return expected
    }

    public static let maxArtifactBytes = BundleArchive.maxTotalBytes

    /// `GET /v1/outboard/jobs/{job_id}/artifacts/{name}` into `directory`.
    /// Checks size and SHA-256 when the server reported them.
    public func downloadArtifact(jobID: String, artifact: JobArtifact, to directory: URL) async throws -> URL {
        let url = try artifactURL(jobID: jobID, artifact: artifact)
        if let reported = artifact.sizeBytes, reported < 0 || UInt64(reported) > Self.maxArtifactBytes {
            throw OutboardAPIError.sizeMismatch(artifact.name)
        }
        var req = request(url)
        req.setValue("*/*", forHTTPHeaderField: "Accept")
        let temp: URL
        let response: URLResponse
        do {
            (temp, response) = try await session.download(for: req, delegate: RedirectGuard.shared)
        } catch {
            throw Self.transportError(error)
        }
        defer { try? FileManager.default.removeItem(at: temp) }
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            // Keep the server's error text; read only the start of the body.
            let head = (try? FileHandle(forReadingFrom: temp)).flatMap { h -> Data? in
                defer { try? h.close() }
                return try? h.read(upToCount: 4096)
            }
            try check(response, data: head)
        }
        try check(response, data: nil)
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        let dest = directory.appendingPathComponent(artifact.name)
        let size = (try? fm.attributesOfItem(atPath: temp.path)[.size] as? Int) ?? -1
        if let expected = artifact.sizeBytes {
            guard size == expected else { throw OutboardAPIError.sizeMismatch(artifact.name) }
        }
        // With no reported size, still refuse anything larger than an archive the studio would open.
        guard size >= 0, UInt64(size) <= Self.maxArtifactBytes else { throw OutboardAPIError.sizeMismatch(artifact.name) }
        if let expected = artifact.sha256?.lowercased(), expected.count == 64 {
            guard try Self.sha256Hex(of: temp) == expected else { throw OutboardAPIError.checksumMismatch(artifact.name) }
        }
        if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
        try fm.moveItem(at: temp, to: dest)
        return dest
    }

    public static func sha256Hex(of url: URL) throws -> String {
        guard let handle = try? FileHandle(forReadingFrom: url) else { throw OutboardAPIError.missingFile(url.lastPathComponent) }
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty {
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

// MARK: - Multipart

public struct MultipartFormBody: Sendable {
    enum Part: Sendable {
        case field(name: String, value: String)
        case file(name: String, url: URL, contentType: String)
    }

    public let boundary: String
    var parts: [Part] = []

    public init(boundary: String = "turnpro-\(UUID().uuidString)") {
        self.boundary = boundary
    }

    public var contentTypeHeader: String { "multipart/form-data; boundary=\(boundary)" }

    public mutating func addField(name: String, value: String) {
        parts.append(.field(name: name, value: value))
    }

    public mutating func addFile(name: String, fileURL: URL, contentType: String) {
        parts.append(.file(name: name, url: fileURL, contentType: contentType))
    }

    /// Quotes and line breaks would break out of the header line.
    static func headerSafe(_ s: String) -> String {
        String(s.unicodeScalars.filter { $0 != "\"" && $0 != "\r" && $0 != "\n" && $0 != "\\" && $0.value >= 0x20 }.map(Character.init))
    }

    public static func contentType(for url: URL) -> String {
        switch url.pathExtension.lowercased() {
        case "mov": "video/quicktime"
        case "mp4", "m4v": "video/mp4"
        case "json": "application/json"
        case "zip": "application/zip"
        case "tif", "tiff": "image/tiff"
        default: "application/octet-stream"
        }
    }

    /// Writes the full body to `url`, copying files in 1 MiB chunks.
    public func write(to url: URL) throws {
        let fm = FileManager.default
        fm.createFile(atPath: url.path, contents: nil)
        guard let out = try? FileHandle(forWritingTo: url) else { throw OutboardAPIError.missingFile(url.lastPathComponent) }
        defer { try? out.close() }
        func put(_ s: String) throws { try out.write(contentsOf: Data(s.utf8)) }
        for part in parts {
            try put("--\(boundary)\r\n")
            switch part {
            case .field(let name, let value):
                try put("Content-Disposition: form-data; name=\"\(Self.headerSafe(name))\"\r\n\r\n")
                try put(value)
            case .file(let name, let fileURL, let contentType):
                try put("Content-Disposition: form-data; name=\"\(Self.headerSafe(name))\"; filename=\"\(Self.headerSafe(fileURL.lastPathComponent))\"\r\n")
                try put("Content-Type: \(Self.headerSafe(contentType))\r\n\r\n")
                guard let input = try? FileHandle(forReadingFrom: fileURL) else {
                    throw OutboardAPIError.missingFile(fileURL.lastPathComponent)
                }
                defer { try? input.close() }
                while let chunk = try input.read(upToCount: 1 << 20), !chunk.isEmpty {
                    try out.write(contentsOf: chunk)
                }
            }
            try put("\r\n")
        }
        try put("--\(boundary)--\r\n")
    }
}

// MARK: - Server provenance

extension OutboardSceneBundle {
    /// Folds the job record's provenance into the display states. Each state
    /// can only go down; any disagreement is reported.
    public mutating func foldServerProvenance(_ server: ManifestProvenance) {
        let before = display
        display.imu = .weakest(display.imu, server.imu)
        display.imuTimeAlignment = .weakest(display.imuTimeAlignment, display.imu)
        display.lidar = .weakest(display.lidar, server.lidar)
        display.pose3D = .weakest(display.pose3D, server.pose3D)
        display.turns = .weakest(display.turns, server.turns)
        display.coaching = .weakest(display.coaching, server.coaching)
        display.perSkiForce = .weakest(display.perSkiForce, server.perSkiForce)
        if display != before {
            warnings.append("The job record reported weaker provenance than the bundle. Showing the weaker states.")
        }
    }
}

/// Refuses every HTTP redirect, so the Bearer token never follows a 30x to
/// another host and artifact downloads cannot be bounced off this origin.
/// The 30x reaches the caller and fails as an HTTP error.
final class RedirectGuard: NSObject, URLSessionTaskDelegate, Sendable {
    static let shared = RedirectGuard()

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest
    ) async -> URLRequest? {
        nil
    }
}
