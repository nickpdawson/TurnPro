import CryptoKit
import Foundation
import Synchronization
import Testing
@testable import TurnProCompanionCore

/// Every test here talks to MockURLProtocol; nothing reaches a real network.
@Suite("Outboard API client", .serialized)
struct OutboardAPIClientTests {
    let base = URL(string: "https://studio.example:8443/turnpro")!

    func client(token: String? = "test-token-value") -> OutboardAPIClient {
        OutboardAPIClient(configuration: ServerConfiguration(baseURL: base, token: token), session: MockURLProtocol.session())
    }

    func jobJSON(_ status: String, id: String = "job_01abc", progress: Double = 0.5, artifacts: [[String: Any]] = [], error: Any? = nil) -> Data {
        var obj: [String: Any] = [
            "job_id": id, "status": status, "stage": "pose", "progress": progress,
            "provenance": ["imu": "measured", "lidar": "estimated", "pose_3d": "estimated", "turns": "estimated", "coaching": "interpreted", "per_ski_force": "unavailable"],
            "artifacts": artifacts
        ]
        if let error { obj["error"] = error }
        return json(obj)
    }

    @Test func healthIsSentWithoutToken() async throws {
        MockURLProtocol.reset { _ in (200, [:], json(["status": "ok", "api_version": "v1", "queue_depth": 2])) }
        let h = try await client().health()
        #expect(h.status == "ok" && h.queueDepth == 2)
        let req = try #require(MockURLProtocol.requests.first)
        #expect(req.url?.absoluteString == "https://studio.example:8443/turnpro/v1/health")
        #expect(req.value(forHTTPHeaderField: "Authorization") == nil)
        #expect(req.httpMethod == "GET")
    }

    @Test func jobUsesBearerTokenAndValidatesID() async throws {
        MockURLProtocol.reset { _ in (200, [:], self.jobJSON("running")) }
        let record = try await client().job(id: "job_01abc")
        #expect(record.status == .running)
        #expect(record.provenance?.perSkiForce == .unavailable)
        let req = try #require(MockURLProtocol.requests.first)
        #expect(req.url?.path == "/turnpro/v1/outboard/jobs/job_01abc")
        #expect(req.value(forHTTPHeaderField: "Authorization") == "Bearer test-token-value")

        MockURLProtocol.reset { _ in (200, [:], Data()) }
        for bad in ["../admin", "job/1", "job?x=1", "", "job%2F", String(repeating: "a", count: 200)] {
            await #expect(throws: OutboardAPIError.invalidJobID(bad)) { _ = try await client().job(id: bad) }
        }
        #expect(MockURLProtocol.requests.isEmpty)
    }

    @Test func noTokenMeansNoAuthHeader() async throws {
        MockURLProtocol.reset { _ in (200, [:], self.jobJSON("queued")) }
        _ = try await client(token: nil).job(id: "job_01abc")
        _ = try await client(token: "").job(id: "job_01abc")
        #expect(MockURLProtocol.requests.allSatisfy { $0.value(forHTTPHeaderField: "Authorization") == nil })
    }

    @Test func errorMapping() async throws {
        MockURLProtocol.reset { _ in (401, [:], json(["detail": "bad token"])) }
        await #expect(throws: OutboardAPIError.unauthorized) { _ = try await client().job(id: "job_01abc") }
        MockURLProtocol.reset { _ in (500, [:], json(["detail": "worker crashed"])) }
        await #expect(throws: OutboardAPIError.http(status: 500, message: "worker crashed")) { _ = try await client().job(id: "job_01abc") }
        MockURLProtocol.reset { _ in (200, [:], Data("not json".utf8)) }
        await #expect(throws: OutboardAPIError.self) { _ = try await client().job(id: "job_01abc") }
        MockURLProtocol.reset { _ in (200, [:], self.jobJSON("running", id: "job_other")) }
        await #expect(throws: OutboardAPIError.jobMismatch(expected: "job_01abc", got: "job_other")) { _ = try await client().job(id: "job_01abc") }
        MockURLProtocol.reset { _ in throw URLError(.cannotConnectToHost) }
        await #expect(throws: OutboardAPIError.self) { _ = try await client().health() }
    }

    @Test func jobRecordDecodingIsLenient() throws {
        let structured = try JSONDecoder().decode(JobRecord.self, from: jobJSON("failed", progress: 7, error: ["code": "E1"]))
        #expect(structured.error == "server reported an error")
        #expect(structured.progress == 1)
        let unknown = try JSONDecoder().decode(JobRecord.self, from: jobJSON("paused"))
        #expect(unknown.status == .unknown("paused"))
        #expect(!unknown.status.isTerminal)
        let plain = try JSONDecoder().decode(JobRecord.self, from: jobJSON("failed", error: "out of memory"))
        #expect(plain.error == "out of memory")
        let none = try JSONDecoder().decode(JobRecord.self, from: jobJSON("queued", error: NSNull()))
        #expect(none.error == nil)
    }

    @Test func createJobSendsMultipart() async throws {
        let dir = try TestPaths.tempDir("upload")
        defer { try? FileManager.default.removeItem(at: dir) }
        let video = dir.appendingPathComponent("clip.mov")
        try Data(repeating: 7, count: 4096).write(to: video)
        let boxes = dir.appendingPathComponent("boxes.json")
        try Data(#"{"schema_version":"boxes/1.0"}"#.utf8).write(to: boxes)
        MockURLProtocol.reset { _ in (202, [:], json(["job_id": "job_01new", "status": "queued", "poll_url": "/v1/outboard/jobs/job_01new"])) }
        let created = try await client().createJob(video: video, metadata: JobMetadata(clipID: "c1"), boxes: boxes)
        #expect(created.jobID == "job_01new")
        let req = try #require(MockURLProtocol.requests.first)
        #expect(req.httpMethod == "POST")
        #expect(req.url?.path == "/turnpro/v1/outboard/jobs")
        #expect(req.value(forHTTPHeaderField: "Authorization") == "Bearer test-token-value")
        #expect(req.value(forHTTPHeaderField: "Content-Type")?.hasPrefix("multipart/form-data; boundary=turnpro-") == true)
        // The temporary body file is cleaned up.
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: FileManager.default.temporaryDirectory.path)
            .filter { $0.hasPrefix("turnpro-upload-") }
        #expect(leftovers.isEmpty)

        MockURLProtocol.reset { _ in (202, [:], json(["job_id": "../../etc", "status": "queued"])) }
        await #expect(throws: OutboardAPIError.invalidJobID("../../etc")) { _ = try await client().createJob(video: video) }
    }

    /// The form createJob uploads, read back from disk: field names from the
    /// API doc, and metadata that never asks for audio.
    @Test func jobFormFieldsMatchTheContract() throws {
        let dir = try TestPaths.tempDir("form")
        defer { try? FileManager.default.removeItem(at: dir) }
        func file(_ name: String) throws -> URL {
            let u = dir.appendingPathComponent(name)
            try Data(name.utf8).write(to: u)
            return u
        }
        let form = try OutboardAPIClient.jobForm(
            video: try file("clip.mov"), metadata: JobMetadata(clipID: "c1"),
            imuBundle: try file("imu.zip"), boxes: try file("boxes.json"), lidarDEM: try file("dem.tif")
        )
        let out = dir.appendingPathComponent("body")
        try form.write(to: out)
        let text = String(decoding: try Data(contentsOf: out), as: UTF8.self)
        for field in ["metadata", "video", "imu_bundle", "boxes", "lidar_dem"] {
            #expect(text.contains("Content-Disposition: form-data; name=\"\(field)\""), "missing \(field)")
        }
        #expect(text.contains("\"include_audio\":false"))
        #expect(text.contains("\"clip_id\":\"c1\""))
        #expect(text.contains("Content-Type: image/tiff"))
        let minimal = try OutboardAPIClient.jobForm(video: try file("v.mp4"), metadata: nil, imuBundle: nil, boxes: nil, lidarDEM: nil)
        try minimal.write(to: out)
        let minimalText = String(decoding: try Data(contentsOf: out), as: UTF8.self)
        #expect(!minimalText.contains("name=\"imu_bundle\""))
        #expect(!minimalText.contains("name=\"metadata\""))
    }

    @Test func redirectsAreRefusedAndCancelIsNotANetworkError() async throws {
        let session = URLSession(configuration: .ephemeral)
        let task = session.dataTask(with: URL(string: "https://studio.example/x")!)
        let response = HTTPURLResponse(url: URL(string: "https://studio.example/x")!, statusCode: 302, httpVersion: nil, headerFields: ["Location": "https://other.example/"])!
        let next = await RedirectGuard.shared.urlSession(session, task: task, willPerformHTTPRedirection: response, newRequest: URLRequest(url: URL(string: "https://other.example/")!))
        #expect(next == nil)
        session.invalidateAndCancel()
        // A 30x that reaches the client fails as an HTTP error, never followed.
        MockURLProtocol.reset { _ in (302, ["Location": "https://other.example/"], Data()) }
        await #expect(throws: OutboardAPIError.http(status: 302, message: "")) { _ = try await client().job(id: "job_01abc") }
        #expect(MockURLProtocol.requests.count == 1)
        #expect(OutboardAPIClient.transportError(URLError(.cancelled)) is CancellationError)
        #expect(OutboardAPIClient.transportError(CancellationError()) is CancellationError)
        #expect(OutboardAPIClient.transportError(URLError(.timedOut)) is OutboardAPIError)
    }

    @Test func multipartBodyLayout() throws {
        let dir = try TestPaths.tempDir("multipart")
        defer { try? FileManager.default.removeItem(at: dir) }
        let video = dir.appendingPathComponent("my\"clip\r\n.mov")
        let payload = Data((0..<3_000_000).map { UInt8($0 % 251) })
        try payload.write(to: video)
        var form = MultipartFormBody(boundary: "BOUNDARY")
        form.addField(name: "metadata", value: #"{"include_audio":false}"#)
        form.addFile(name: "video", fileURL: video, contentType: MultipartFormBody.contentType(for: video))
        let out = dir.appendingPathComponent("body")
        try form.write(to: out)
        let body = try Data(contentsOf: out)
        let text = String(decoding: body.prefix(400), as: UTF8.self)
        #expect(form.contentTypeHeader == "multipart/form-data; boundary=BOUNDARY")
        #expect(text.hasPrefix("--BOUNDARY\r\nContent-Disposition: form-data; name=\"metadata\"\r\n\r\n{\"include_audio\":false}\r\n--BOUNDARY\r\n"))
        #expect(text.contains("name=\"video\"; filename=\"myclip.mov\"\r\nContent-Type: video/quicktime\r\n\r\n"))
        #expect(body.suffix(14) == Data("--BOUNDARY--\r\n".utf8))
        #expect(body.range(of: payload) != nil)
        #expect(MultipartFormBody.contentType(for: URL(fileURLWithPath: "a.mp4")) == "video/mp4")
        #expect(MultipartFormBody.contentType(for: URL(fileURLWithPath: "a.tif")) == "image/tiff")
        var missing = MultipartFormBody()
        missing.addFile(name: "video", fileURL: dir.appendingPathComponent("nope.mov"), contentType: "video/quicktime")
        #expect(throws: OutboardAPIError.self) { try missing.write(to: dir.appendingPathComponent("b2")) }
    }

    @Test func pollingWalksStatesToTerminal() async throws {
        let sequence = Mutex(["queued", "queued", "running", "running", "succeeded"])
        MockURLProtocol.reset { _ in
            let s = sequence.withLock { $0.count > 1 ? $0.removeFirst() : $0[0] }
            return (200, [:], self.jobJSON(s, artifacts: [["name": "outboard_scene.zip", "kind": "outboard_scene"]]))
        }
        let seen = Mutex<[String]>([])
        let slept = Mutex(0)
        let final = try await client().pollUntilTerminal(
            id: "job_01abc",
            interval: .seconds(2),
            sleep: { _ in slept.withLock { $0 += 1 } },
            onUpdate: { r in seen.withLock { $0.append(r.status.rawValue) } }
        )
        #expect(final.status == .succeeded)
        #expect(seen.withLock { $0 } == ["queued", "queued", "running", "running", "succeeded"])
        #expect(slept.withLock { $0 } == 4)
        #expect(final.artifact(kind: "outboard_scene")?.name == "outboard_scene.zip")
    }

    @Test func pollingStopsOnFailureAndTimesOut() async throws {
        MockURLProtocol.reset { _ in (200, [:], self.jobJSON("failed", error: "no person found")) }
        let failed = try await client().pollUntilTerminal(id: "job_01abc", sleep: { _ in })
        #expect(failed.status == .failed && failed.error == "no person found")

        MockURLProtocol.reset { _ in (200, [:], self.jobJSON("running")) }
        await #expect(throws: OutboardAPIError.timedOut(lastStatus: "running")) {
            _ = try await client().pollUntilTerminal(id: "job_01abc", interval: .seconds(5), timeout: .seconds(20), sleep: { _ in })
        }
        #expect(MockURLProtocol.requests.count == 5)

        MockURLProtocol.reset { _ in (200, [:], self.jobJSON("cancelled")) }
        #expect(try await client().pollUntilTerminal(id: "job_01abc", sleep: { _ in }).status == .cancelled)
    }

    @Test func deleteJob() async throws {
        MockURLProtocol.reset { _ in (204, [:], Data()) }
        try await client().deleteJob(id: "job_01abc")
        let req = try #require(MockURLProtocol.requests.first)
        #expect(req.httpMethod == "DELETE")
        #expect(req.value(forHTTPHeaderField: "Authorization") == "Bearer test-token-value")
    }

    @Test func artifactURLsStayOnThisServerAndJob() throws {
        let c = client()
        let expected = "https://studio.example:8443/turnpro/v1/outboard/jobs/job_01abc/artifacts/diorama.usdz"
        for url in [nil, "/v1/outboard/jobs/job_01abc/artifacts/diorama.usdz", "/turnpro/v1/outboard/jobs/job_01abc/artifacts/diorama.usdz", expected] {
            let u = try c.artifactURL(jobID: "job_01abc", artifact: JobArtifact(name: "diorama.usdz", url: url))
            #expect(u.absoluteString == expected)
        }
        let refused = [
            "https://attacker.example/turnpro/v1/outboard/jobs/job_01abc/artifacts/diorama.usdz",
            "http://studio.example:8443/turnpro/v1/outboard/jobs/job_01abc/artifacts/diorama.usdz",
            "https://studio.example:9999/turnpro/v1/outboard/jobs/job_01abc/artifacts/diorama.usdz",
            "/v1/outboard/jobs/job_OTHER/artifacts/diorama.usdz",
            "/v1/outboard/jobs/job_01abc/artifacts/other.usdz",
            "//attacker.example/v1/outboard/jobs/job_01abc/artifacts/diorama.usdz",
            "\(expected)?redirect=1"
        ]
        for url in refused {
            #expect(throws: OutboardAPIError.unsafeArtifact("diorama.usdz")) {
                try c.artifactURL(jobID: "job_01abc", artifact: JobArtifact(name: "diorama.usdz", url: url))
            }
        }
        for name in ["../manifest.json", "a/b.zip", "..", ""] {
            #expect(throws: OutboardAPIError.unsafeArtifact(name)) { try c.artifactURL(jobID: "job_01abc", artifact: JobArtifact(name: name)) }
        }
    }

    @Test func downloadVerifiesChecksumAndSize() async throws {
        let dir = try TestPaths.tempDir("download")
        defer { try? FileManager.default.removeItem(at: dir) }
        let payload = Data("PK fake zip payload".utf8)
        let sha = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        MockURLProtocol.reset { _ in (200, ["Content-Type": "application/zip"], payload) }
        let good = JobArtifact(name: "outboard_scene.zip", kind: "outboard_scene", sizeBytes: payload.count, sha256: sha.uppercased())
        let saved = try await client().downloadArtifact(jobID: "job_01abc", artifact: good, to: dir)
        #expect(saved.lastPathComponent == "outboard_scene.zip")
        #expect(try Data(contentsOf: saved) == payload)
        let req = try #require(MockURLProtocol.requests.first)
        #expect(req.value(forHTTPHeaderField: "Authorization") == "Bearer test-token-value")

        let wrongSha = JobArtifact(name: "bad.zip", sizeBytes: payload.count, sha256: String(repeating: "0", count: 64))
        await #expect(throws: OutboardAPIError.checksumMismatch("bad.zip")) { _ = try await client().downloadArtifact(jobID: "job_01abc", artifact: wrongSha, to: dir) }
        let wrongSize = JobArtifact(name: "short.zip", sizeBytes: 3)
        await #expect(throws: OutboardAPIError.sizeMismatch("short.zip")) { _ = try await client().downloadArtifact(jobID: "job_01abc", artifact: wrongSize, to: dir) }
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("bad.zip").path))
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("short.zip").path))

        MockURLProtocol.reset { _ in (404, [:], json(["detail": "unknown artifact"])) }
        await #expect(throws: OutboardAPIError.http(status: 404, message: "unknown artifact")) {
            _ = try await client().downloadArtifact(jobID: "job_01abc", artifact: JobArtifact(name: "gone.zip"), to: dir)
        }
    }

    @Test func baseURLParsingAndTransportWarnings() throws {
        #expect(ServerConfiguration.defaultBaseURL.absoluteString == "http://127.0.0.1:8780")
        #expect(try ServerConfiguration.parseBaseURL("  https://gpu.example:8780/ ").host == "gpu.example")
        for bad in ["ftp://x.example", "gpu.example:8780", "https://user:pw@gpu.example", "https://gpu.example?x=1", "https://gpu.example#f", "", "http://"] {
            #expect(throws: OutboardAPIError.self) { try ServerConfiguration.parseBaseURL(bad) }
        }
        #expect(ServerConfiguration(baseURL: URL(string: "http://127.0.0.1:8780")!, token: "t").sendsTokenInClear == false)
        #expect(ServerConfiguration(baseURL: URL(string: "http://localhost:8780")!, token: "t").sendsTokenInClear == false)
        #expect(ServerConfiguration(baseURL: URL(string: "http://gpu.example:8780")!, token: "t").sendsTokenInClear == true)
        #expect(ServerConfiguration(baseURL: URL(string: "http://gpu.example:8780")!, token: nil).sendsTokenInClear == false)
        #expect(ServerConfiguration(baseURL: URL(string: "https://gpu.example")!, token: "t").sendsTokenInClear == false)
        let plain = OutboardAPIClient(configuration: ServerConfiguration(baseURL: URL(string: "http://127.0.0.1:8780/")!))
        #expect(try plain.endpoint("/v1/health").absoluteString == "http://127.0.0.1:8780/v1/health")
    }

    /// A token belongs to the origin it was typed or stored for. Editing the
    /// URL never carries it to another server.
    @Test func serverSettingsKeepTokensWithTheirOrigin() throws {
        let store = InMemoryTokenStore()
        try store.saveToken("token-a", for: URL(string: "https://a.example:8780")!)
        var s = ServerSettings(urlText: "https://a.example:8780", store: store)
        #expect(s.configuration?.token == "token-a")
        #expect(s.tokenSaved)

        // Switch to B without pressing Return: A's token must not follow.
        s.setURLText("https://b.example:8780")
        #expect(s.token.value == "")
        #expect(s.configuration?.baseURL.host == "b.example")
        #expect(s.configuration?.token == nil)
        try s.saveToken()
        #expect(try store.readToken(for: URL(string: "https://b.example:8780")!) == nil)

        // A token typed for B is stored for B only.
        s.setTokenText("token-b")
        try s.saveToken()
        #expect(try store.readToken(for: URL(string: "https://b.example:8780")!) == "token-b")
        #expect(try store.readToken(for: URL(string: "https://a.example:8780")!) == "token-a")

        // Path edits on the same origin keep the token; going back to A restores A's.
        s.setURLText("https://b.example:8780/turnpro")
        #expect(s.configuration?.token == "token-b")
        s.setURLText("https://a.example:8780")
        #expect(s.configuration?.token == "token-a")

        // Half-typed URLs carry no token at all.
        s.setURLText("https://")
        #expect(s.configuration == nil)
        #expect(s.token.value == "")
        s.setTokenText("typed-while-invalid")
        s.setURLText("https://a.example:8780")
        #expect(s.configuration?.token == "token-a")

        let bound = OriginBoundToken(value: "t", origin: "https://a.example:8780")
        #expect(bound.value(for: URL(string: "https://a.example:8780/x")!) == "t")
        #expect(bound.value(for: URL(string: "http://a.example:8780")!) == nil)
        #expect(bound.value(for: URL(string: "https://a.example:9000")!) == nil)

        try s.forgetToken()
        #expect(try store.readToken(for: URL(string: "https://a.example:8780")!) == nil)
        #expect(!s.tokenSaved)
    }

    @Test func tokenStoreKeysByOrigin() throws {
        let store = InMemoryTokenStore()
        let a = URL(string: "https://gpu.example:8780/x")!
        let sameOrigin = URL(string: "https://GPU.example:8780/other")!
        let otherPort = URL(string: "https://gpu.example:9000")!
        #expect(try store.readToken(for: a) == nil)
        try store.saveToken("secret-a", for: a)
        #expect(try store.readToken(for: sameOrigin) == "secret-a")
        #expect(try store.readToken(for: otherPort) == nil)
        try store.deleteToken(for: a)
        #expect(try store.readToken(for: a) == nil)
        #expect(tokenAccount(for: URL(string: "http://127.0.0.1:8780")!) == "http://127.0.0.1:8780")
    }
}
