import Foundation
import Testing

/// mac-studio/ is published as open source. This scan keeps private hosts,
/// addresses, personal paths and credentials out of it. Private names are not
/// listed here in any form (hashes of short words can be reversed by
/// guessing). Supply them at run time through `TP_PUBLIC_SAFETY_DENYLIST`
/// (comma separated words or word pairs), for example from a CI secret.
/// Generic patterns are built from pieces so this file does not trip its own
/// scan.
@Suite("Public-safety scan")
struct PublicSafetyTests {
    static let textExtensions: Set<String> = ["swift", "md", "json", "txt", "yml", "yaml", "plist", "sh", "gitignore", "resolved"]

    static func files() -> [URL] {
        let root = TestPaths.package
        guard let walker = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.isDirectoryKey]) else { return [] }
        var out: [URL] = []
        for case let url as URL in walker {
            let name = url.lastPathComponent
            if name == ".build" || name == ".swiftpm" || name == ".git" {
                walker.skipDescendants()
                continue
            }
            let ext = url.pathExtension.isEmpty ? name.replacingOccurrences(of: ".", with: "") : url.pathExtension
            if textExtensions.contains(ext) { out.append(url) }
        }
        return out
    }

    static func j(_ parts: String...) -> String { parts.joined() }

    /// Private words and word pairs, comma separated, from the environment.
    static var localDenylist: Set<String> {
        let raw = ProcessInfo.processInfo.environment["TP_PUBLIC_SAFETY_DENYLIST"] ?? ""
        return Set(raw.lowercased().split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty })
    }

    /// Words and adjacent word pairs of `text`, lowercased.
    static func wordsAndPairs(_ text: String) -> Set<String> {
        let words = text.lowercased().split { !($0.isLetter || $0.isNumber) }.map(String.init)
        var out = Set(words)
        for i in 0..<max(words.count - 1, 0) { out.insert(words[i] + " " + words[i + 1]) }
        return out
    }

    /// Public terms: personal path prefixes and licence-restricted model names.
    static let forbiddenWords: [String] = [
        j("/Us", "ers/"), j("/ho", "me/"), j("yolox_", "humanart"), j("sm", "plx"), j("sm", "pl-x"), j("ma", "no_")
    ]
    /// Whole-word matches only, so ordinary words that contain them pass.
    static let forbiddenWholeWords: [String] = [j("sm", "pl"), j("ma", "no")]

    static let forbiddenPatterns: [String] = [
        j("\\b1", "0\\.\\d{1,3}\\.\\d{1,3}\\.\\d{1,3}\\b"),
        j("\\b19", "2\\.168\\.\\d{1,3}\\.\\d{1,3}\\b"),
        j("\\b17", "2\\.(1[6-9]|2\\d|3[01])\\.\\d{1,3}\\.\\d{1,3}\\b"),
        j("\\b100\\.(6[4-9]|[7-9]\\d|1[01]\\d|12[0-7])", "\\.\\d{1,3}\\.\\d{1,3}\\b"),
        j("gh", "p_[A-Za-z0-9]{20,}"),
        j("glp", "at-[A-Za-z0-9_-]{16,}"),
        j("sk-", "[A-Za-z0-9]{24,}"),
        j("AK", "IA[0-9A-Z]{16}"),
        j("-----BEGIN ", "[A-Z ]*PRIVATE KEY"),
        j("Bearer ", "[A-Za-z0-9._~+/-]{24,}")
    ]

    static let allowedHosts: Set<String> = ["127.0.0.1", "localhost", "[::1]", "example.com", "example.org", "www.apache.org", "swift.org", "www.swift.org"]

    @Test func scanFindsFiles() {
        let names = Self.files().map(\.lastPathComponent)
        #expect(names.contains("Package.swift"))
        #expect(names.contains("PublicSafetyTests.swift"))
        #expect(names.contains("README.md"))
    }

    @Test func noPrivateHostsAddressesOrSecrets() throws {
        var findings: [String] = []
        let regexes = try Self.forbiddenPatterns.map { try NSRegularExpression(pattern: $0) }
        let hostRegex = try NSRegularExpression(pattern: "https?://([^/\\s\"'()<>`]+)")
        for file in Self.files() {
            let text = try String(contentsOf: file, encoding: .utf8)
            let lower = text.lowercased()
            let name = file.path.replacingOccurrences(of: TestPaths.package.path, with: "")
            for word in Self.forbiddenWords where lower.contains(word) {
                findings.append("\(name): contains \(word.prefix(3))…")
            }
            let tokens = Self.wordsAndPairs(text)
            for w in Self.forbiddenWholeWords where tokens.contains(w) {
                findings.append("\(name): contains the word \(w.prefix(2))…")
            }
            let denylist = Self.localDenylist
            for token in tokens where denylist.contains(token) {
                findings.append("\(name): contains a private name (\(token.prefix(2))…)")
            }
            let range = NSRange(text.startIndex..., in: text)
            for (i, r) in regexes.enumerated() where r.firstMatch(in: text, range: range) != nil {
                findings.append("\(name): matches pattern #\(i)")
            }
            for m in hostRegex.matches(in: text, range: range) {
                guard let hr = Range(m.range(at: 1), in: text) else { continue }
                var host = String(text[hr]).lowercased()
                if let at = host.lastIndex(of: "@") { host = String(host[host.index(after: at)...]) }
                if let cut = host.firstIndex(where: { $0 == "?" || $0 == "#" }) { host = String(host[..<cut]) }
                if let colon = host.lastIndex(of: ":"), !host.hasPrefix("[") { host = String(host[..<colon]) }
                if host.contains("\\(") { continue }
                let ok = Self.allowedHosts.contains(host) || host.hasSuffix(".example") || host == "example"
                if !ok { findings.append("\(name): links to \(host)") }
            }
        }
        #expect(findings.isEmpty, "\(findings.joined(separator: "\n"))")
    }

    /// The scan itself must catch what it is meant to catch.
    @Test func scanPatternsWork() throws {
        let samples = [
            Self.j("10.", "0.0.1"), Self.j("192.", "168.0.1"), Self.j("172.", "20.3.4"),
            Self.j("ghp_", String(repeating: "a", count: 30)), Self.j("Bearer ", String(repeating: "x", count: 30))
        ]
        let regexes = try Self.forbiddenPatterns.map { try NSRegularExpression(pattern: $0) }
        for s in samples {
            let hit = regexes.contains { $0.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) != nil }
            #expect(hit, "pattern missed a sample")
        }
        let clean = "Bearer \\(token) http://127.0.0.1:8780 172.15.0.1 10.5"
        let hit = regexes.contains { $0.firstMatch(in: clean, range: NSRange(clean.startIndex..., in: clean)) != nil }
        #expect(!hit)
    }

    @Test func denylistMatchesWordsAndPairs() {
        // A made-up name stands in for the private ones.
        let tokens = Self.wordsAndPairs("Clip: Alpine_Meadow-take2.mov")
        #expect(tokens.contains("alpine meadow"))
        #expect(tokens.contains("take2"))
        #expect(Self.wordsAndPairs(Self.j("A ma", "no-a-ma", "no")).contains(Self.j("ma", "no")))
        #expect(!Self.wordsAndPairs("manoeuvre").contains(Self.j("ma", "no")))
    }
}
