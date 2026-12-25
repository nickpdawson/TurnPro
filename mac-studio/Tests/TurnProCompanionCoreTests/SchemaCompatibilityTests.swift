import Foundation
import Testing
@testable import TurnProCompanionCore

/// Checks a JSON value against the subset of JSON Schema 2020-12 the
/// manifest schema uses: type (incl. unions), const, enum, required,
/// properties, exclusiveMinimum, minLength and local $ref.
struct MiniSchemaValidator {
    let root: [String: Any]

    func validate(_ value: Any?, against schema: [String: Any], path: String = "$") -> [String] {
        var s = schema
        if let ref = s["$ref"] as? String {
            s = resolve(ref)
        }
        var errors: [String] = []
        if let types = s["type"] {
            let allowed = (types as? [String]) ?? [types as! String]
            if !allowed.contains(where: { matches(value, type: $0) }) {
                errors.append("\(path): expected \(allowed), got \(String(describing: value))")
                return errors
            }
        }
        if let c = s["const"] {
            if !(c as AnyObject).isEqual(value) { errors.append("\(path): expected const \(c)") }
        }
        if let options = s["enum"] as? [Any] {
            if !options.contains(where: { ($0 as AnyObject).isEqual(value) }) { errors.append("\(path): \(String(describing: value)) not in enum") }
        }
        if let min = s["exclusiveMinimum"] as? Double, let n = (value as? NSNumber)?.doubleValue, !(n > min) {
            errors.append("\(path): \(n) must be > \(min)")
        }
        if let minLen = s["minLength"] as? Int, let str = value as? String, str.count < minLen {
            errors.append("\(path): shorter than \(minLen)")
        }
        if let obj = value as? [String: Any] {
            for key in (s["required"] as? [String]) ?? [] where obj[key] == nil {
                errors.append("\(path): missing \(key)")
            }
            for (key, sub) in (s["properties"] as? [String: Any]) ?? [:] {
                if let v = obj[key], let subSchema = sub as? [String: Any] {
                    errors += validate(v is NSNull ? nil : v, against: subSchema, path: "\(path).\(key)")
                }
            }
        }
        return errors
    }

    func resolve(_ ref: String) -> [String: Any] {
        var node: Any = root
        for part in ref.dropFirst(2).split(separator: "/") {
            node = (node as! [String: Any])[String(part)]!
        }
        return node as! [String: Any]
    }

    func matches(_ value: Any?, type: String) -> Bool {
        switch type {
        case "null": return value == nil || value is NSNull
        case "string": return value is String
        case "object": return value is [String: Any]
        case "number":
            guard let n = value as? NSNumber else { return false }
            return CFGetTypeID(n) != CFBooleanGetTypeID()
        case "boolean":
            guard let n = value as? NSNumber else { return false }
            return CFGetTypeID(n) == CFBooleanGetTypeID()
        default: return false
        }
    }
}

@Suite("outboard_scene/1.0 schema alignment")
struct SchemaCompatibilityTests {
    let schema: [String: Any]

    init() throws {
        let data = try Data(contentsOf: TestPaths.schema)
        schema = try JSONSerialization.jsonObject(with: data) as! [String: Any]
    }

    var properties: [String: Any] { schema["properties"] as! [String: Any] }

    @Test func provenanceEnumMatchesSwift() {
        let defs = schema["$defs"] as! [String: Any]
        let prov = defs["provenance"] as! [String: Any]
        #expect(prov["enum"] as! [String] == ProvenanceState.allCases.map(\.rawValue))
    }

    @Test func requiredKeysMatchSwift() {
        #expect(Set(schema["required"] as! [String]) == Set(OutboardSceneManifest.requiredWireKeys))
        let prov = properties["provenance"] as! [String: Any]
        #expect(Set(prov["required"] as! [String]) == Set(ManifestProvenance.wireKeys))
        let assets = properties["assets"] as! [String: Any]
        #expect(Set(assets["required"] as! [String]) == Set(ManifestAssets.requiredWireKeys))
    }

    @Test func everySchemaPropertyHasASwiftField() {
        #expect(Set(properties.keys) == Set(OutboardSceneManifest.wireKeys))
        let assets = (properties["assets"] as! [String: Any])["properties"] as! [String: Any]
        #expect(Set(assets.keys) == Set(ManifestAssets.wireKeys))
        let prov = (properties["provenance"] as! [String: Any])["properties"] as! [String: Any]
        #expect(Set(prov.keys) == Set(ManifestProvenance.wireKeys))
        #expect((properties["schema_version"] as! [String: Any])["const"] as? String == OutboardSceneManifest.schemaVersion)
    }

    @Test func encodedManifestValidates() throws {
        let manifest = OutboardSceneManifest(
            clipID: "clip-1",
            videoFilename: "clip.mov",
            fpsNominal: 59.94,
            durationS: 12.5,
            pipelineVersion: "test",
            provenance: ManifestProvenance(imu: .measured, lidar: .estimated, pose3D: .estimated, turns: .estimated, coaching: .interpreted, perSkiForce: .unavailable),
            assets: ManifestAssets(somaRigUSDZ: "soma_rig.usdz", terrainPlinthUSDZ: "diorama.usdz")
        )
        let obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest))
        #expect(MiniSchemaValidator(root: schema).validate(obj, against: schema).isEmpty)
        let demo = try JSONSerialization.jsonObject(with: JSONEncoder().encode(SyntheticDemoBundleFactory.make().bundle.manifest))
        #expect(MiniSchemaValidator(root: schema).validate(demo, against: schema).isEmpty)
    }

    @Test func validatorCatchesBadManifests() {
        let v = MiniSchemaValidator(root: schema)
        let bad: [String: Any] = [
            "schema_version": "outboard_scene/2.0", "clip_id": "", "fps_nominal": 0, "duration_s": 1,
            "provenance": ["imu": "certain"], "assets": ["timeline": "a"]
        ]
        let errors = v.validate(bad, against: schema)
        #expect(errors.contains { $0.contains("const") })
        #expect(errors.contains { $0.contains("clip_id") })
        #expect(errors.contains { $0.contains("fps_nominal") })
        #expect(errors.contains { $0.contains("not in enum") })
        #expect(errors.contains { $0.contains("missing soma_track") })
    }

    @Test func decodesNullsAndUnknownKeys() throws {
        let text = """
        {"schema_version":"outboard_scene/1.0","clip_id":"c","video_filename":null,"fps_nominal":30,"duration_s":2,
         "future_key":{"x":1},"provenance":{"imu":"unavailable","lidar":"unavailable","pose_3d":"estimated","turns":"estimated","coaching":"interpreted","per_ski_force":"unavailable"},
         "assets":{"timeline":"t.json","soma_rig_usdz":null,"soma_track":"s.json","imu_g25":"i.json","terrain_plinth_usdz":null,"turns":"u.json"}}
        """
        let m = try JSONDecoder().decode(OutboardSceneManifest.self, from: Data(text.utf8))
        #expect(m.videoFilename == nil)
        #expect(m.assets.somaRigUSDZ == nil)
        try m.validate()
        let back = try JSONSerialization.jsonObject(with: JSONEncoder().encode(m))
        #expect(MiniSchemaValidator(root: schema).validate(back, against: schema).isEmpty)
    }

    @Test func rejectsUnknownProvenanceAndVersion() throws {
        let text = """
        {"schema_version":"outboard_scene/1.0","clip_id":"c","fps_nominal":30,"duration_s":2,
         "provenance":{"imu":"guessed","lidar":"unavailable","pose_3d":"estimated","turns":"estimated","coaching":"interpreted","per_ski_force":"unavailable"},
         "assets":{"timeline":"t","soma_track":"s","imu_g25":"i","turns":"u"}}
        """
        #expect(throws: DecodingError.self) { try JSONDecoder().decode(OutboardSceneManifest.self, from: Data(text.utf8)) }
        var m = SyntheticDemoBundleFactory.make().bundle.manifest
        m.schemaVersion = "outboard_scene/0.9"
        #expect(throws: SceneBundleError.unsupportedSchema("outboard_scene/0.9")) { try m.validate() }
        m.schemaVersion = OutboardSceneManifest.schemaVersion
        m.durationS = .nan
        #expect(throws: SceneBundleError.self) { try m.validate() }
    }

    /// The JSON examples in docs/outboard_api_v1.md decode into the client models.
    @Test func apiDocExamplesDecode() throws {
        let doc = try String(contentsOf: TestPaths.apiDoc, encoding: .utf8)
        let blocks = doc.components(separatedBy: "```json").dropFirst().map { $0.components(separatedBy: "```")[0] }
        #expect(blocks.count >= 4)
        var sawHealth = false, sawCreated = false, sawJob = false, sawMetadata = false
        for block in blocks {
            let data = Data(block.utf8)
            guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
            if obj["engine"] != nil {
                let h = try JSONDecoder().decode(HealthResponse.self, from: data)
                #expect(h.apiVersion == "v1")
                sawHealth = true
            } else if obj["artifacts"] != nil {
                let j = try JSONDecoder().decode(JobRecord.self, from: data)
                #expect(j.status == .succeeded)
                #expect(j.provenance?.perSkiForce == .unavailable)
                #expect(j.artifact(kind: "outboard_scene")?.name == "outboard_scene.zip")
                #expect(j.artifact(kind: "diorama_usdz")?.name == "diorama.usdz")
                sawJob = true
            } else if obj["poll_url"] != nil {
                let c = try JSONDecoder().decode(JobCreated.self, from: data)
                #expect(c.status == .queued)
                sawCreated = true
            } else if obj["requested_outputs"] != nil {
                let m = try JSONDecoder().decode(JobMetadata.self, from: data)
                #expect(m.includeAudio == false)
                sawMetadata = true
            }
        }
        #expect(sawHealth && sawCreated && sawJob && sawMetadata)
    }

    @Test func metadataDefaultsAreSilent() throws {
        let m = JobMetadata()
        #expect(m.includeAudio == false)
        let obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(m)) as! [String: Any]
        #expect(obj["include_audio"] as? Bool == false)
        #expect(obj["client_version"] as? String == "mac-studio/0.1.0")
    }
}
