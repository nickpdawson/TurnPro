import Foundation
import Synchronization
@testable import TurnProCompanionCore

enum TestPaths {
    /// `mac-studio/`
    static let package: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    /// Repository root (holds schema/ and docs/).
    static let repo: URL = package.deletingLastPathComponent()
    static let schema = repo.appendingPathComponent("schema/outboard_scene_1_0.schema.json")
    static let apiDoc = repo.appendingPathComponent("docs/outboard_api_v1.md")

    static func tempDir(_ label: String = "t") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tpcs-\(label)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
}

/// Answers every request from a handler and records what was asked.
/// Tests that use it live in one serialized suite.
final class MockURLProtocol: URLProtocol, @unchecked Sendable {
    typealias Handler = @Sendable (URLRequest) throws -> (Int, [String: String], Data)

    struct State {
        var handler: Handler?
        var requests: [URLRequest] = []
    }

    static let state = Mutex(State())

    static func reset(_ handler: @escaping Handler) {
        state.withLock { $0 = State(handler: handler, requests: []) }
    }

    static var requests: [URLRequest] { state.withLock { $0.requests } }

    static func session() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let handler = Self.state.withLock { s -> Handler? in
            s.requests.append(request)
            return s.handler
        }
        do {
            guard let handler else { throw URLError(.badServerResponse) }
            let (status, headers, data) = try handler(request)
            let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}

func json(_ object: Any) -> Data {
    try! JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
}

func approx(_ a: Float, _ b: Float, _ tol: Float = 1e-4) -> Bool { abs(a - b) <= tol }
func approx(_ a: Double, _ b: Double, _ tol: Double = 1e-9) -> Bool { abs(a - b) <= tol }
