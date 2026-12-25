import Foundation
import Security
import Synchronization

/// Where the server Bearer token lives. The app uses the Keychain; tests use
/// memory. The token is never written to user defaults or to disk in clear.
public protocol TokenStore: Sendable {
    func readToken(for server: URL) throws -> String?
    func saveToken(_ token: String, for server: URL) throws
    func deleteToken(for server: URL) throws
}

public enum TokenStoreError: Error, Equatable, Sendable {
    case keychain(OSStatus)
    case badData
    case originMismatch
}

/// Tokens keyed by server origin (scheme, host, port), so a token entered for
/// one server is never sent to another.
public func tokenAccount(for server: URL) -> String {
    let scheme = server.scheme?.lowercased() ?? "http"
    let host = server.host?.lowercased() ?? ""
    let port = server.port.map { ":\($0)" } ?? ""
    return "\(scheme)://\(host)\(port)"
}

public struct KeychainTokenStore: TokenStore {
    public static let defaultService = "TurnPro Companion Studio server token"
    public let service: String

    public init(service: String = Self.defaultService) {
        self.service = service
    }

    func baseQuery(_ server: URL) -> [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: tokenAccount(for: server)
        ]
    }

    public func readToken(for server: URL) throws -> String? {
        var query = baseQuery(server)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        if status == errSecItemNotFound { return nil }
        guard status == errSecSuccess else { throw TokenStoreError.keychain(status) }
        guard let data = item as? Data, let token = String(data: data, encoding: .utf8) else { throw TokenStoreError.badData }
        return token
    }

    public func saveToken(_ token: String, for server: URL) throws {
        let data = Data(token.utf8)
        let update: [String: Any] = [kSecValueData as String: data]
        let status = SecItemUpdate(baseQuery(server) as CFDictionary, update as CFDictionary)
        if status == errSecItemNotFound {
            var add = baseQuery(server)
            add[kSecValueData as String] = data
            add[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlocked
            let addStatus = SecItemAdd(add as CFDictionary, nil)
            guard addStatus == errSecSuccess else { throw TokenStoreError.keychain(addStatus) }
        } else if status != errSecSuccess {
            throw TokenStoreError.keychain(status)
        }
    }

    public func deleteToken(for server: URL) throws {
        let status = SecItemDelete(baseQuery(server) as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else { throw TokenStoreError.keychain(status) }
    }
}

public final class InMemoryTokenStore: TokenStore {
    private let tokens = Mutex<[String: String]>([:])

    public init() {}

    public func readToken(for server: URL) throws -> String? {
        tokens.withLock { $0[tokenAccount(for: server)] }
    }

    public func saveToken(_ token: String, for server: URL) throws {
        tokens.withLock { $0[tokenAccount(for: server)] = token }
    }

    public func deleteToken(for server: URL) throws {
        _ = tokens.withLock { $0.removeValue(forKey: tokenAccount(for: server)) }
    }
}

/// A token together with the server origin it was typed or loaded for.
public struct OriginBoundToken: Sendable, Equatable {
    public var value: String
    /// `tokenAccount(for:)` of the server, or nil when no URL parsed.
    public var origin: String?

    public init(value: String, origin: String?) {
        self.value = value
        self.origin = origin
    }

    /// The token, only when `server` has the same origin and the token is not empty.
    public func value(for server: URL) -> String? {
        guard !value.isEmpty, let origin, origin == tokenAccount(for: server) else { return nil }
        return value
    }
}

/// The server URL and token as the settings form holds them. Changing the URL
/// to another origin reloads that origin's token, so a token typed or stored
/// for one server is never paired with another server's URL.
public struct ServerSettings: Sendable {
    public private(set) var urlText: String
    public private(set) var token: OriginBoundToken
    public private(set) var tokenSaved: Bool
    let store: TokenStore

    public init(urlText: String, store: TokenStore) {
        self.urlText = urlText
        self.store = store
        self.token = OriginBoundToken(value: "", origin: nil)
        self.tokenSaved = false
        reloadToken()
    }

    public var parsedURL: URL? { try? ServerConfiguration.parseBaseURL(urlText) }
    public var origin: String? { parsedURL.map(tokenAccount(for:)) }

    /// Only ever carries a token bound to the URL's own origin.
    public var configuration: ServerConfiguration? {
        guard let url = parsedURL else { return nil }
        return ServerConfiguration(baseURL: url, token: token.value(for: url))
    }

    public mutating func setURLText(_ text: String) {
        urlText = text
        if origin != token.origin { reloadToken() }
    }

    public mutating func setTokenText(_ text: String) {
        token = OriginBoundToken(value: text, origin: origin)
    }

    public mutating func reloadToken() {
        guard let url = parsedURL else {
            token = OriginBoundToken(value: "", origin: nil)
            tokenSaved = false
            return
        }
        let stored = (try? store.readToken(for: url)) ?? nil
        token = OriginBoundToken(value: stored ?? "", origin: tokenAccount(for: url))
        tokenSaved = stored?.isEmpty == false
    }

    /// Stores the token under the URL's origin. Refuses when the token was
    /// entered for another origin.
    public mutating func saveToken() throws {
        guard let url = parsedURL else { throw OutboardAPIError.invalidBaseURL(urlText) }
        guard token.origin == tokenAccount(for: url) else {
            reloadToken()
            throw TokenStoreError.originMismatch
        }
        if token.value.isEmpty {
            try store.deleteToken(for: url)
            tokenSaved = false
        } else {
            try store.saveToken(token.value, for: url)
            tokenSaved = true
        }
    }

    public mutating func forgetToken() throws {
        token.value = ""
        try saveToken()
    }
}
