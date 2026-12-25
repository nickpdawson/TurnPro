import Foundation
import simd
import Testing
@testable import TurnProCompanionCore

@Suite("SOMA track codec")
struct SomaTrackTests {
    let track = SyntheticDemoBundleFactory.make().bundle.track

    func document(binary: Bool) -> (SomaTrackDocument, Data) {
        let packed = track.packBinary()
        let doc = SomaTrackDocument(
            provenance: .estimated, model: nil, jointNames: track.jointNames, parentIndices: track.parentIndices,
            frameCount: track.frameCount, binaryFile: binary ? "soma_track_77j.bin" : nil, layout: packed.layout,
            restOffsetsM: track.restOffsets.map { [$0.x, $0.y, $0.z] },
            inline: binary ? nil : [
                "root_translation_m": FlatFloatArray(track.rootTranslation),
                "root_rotation_quat_xyzw": FlatFloatArray(track.rootRotation),
                "joint_rotations_quat_xyzw": FlatFloatArray(track.jointRotations),
                "joint_occlusion_prob": FlatFloatArray(track.jointOcclusion),
                "com_world_m": FlatFloatArray(track.comWorld)
            ]
        )
        return (doc, packed.data)
    }

    @Test func binaryRoundTrip() throws {
        let (doc, data) = document(binary: true)
        #expect(data.count == track.frameCount * (3 + 4 + track.jointCount * 4 + track.jointCount + 3) * 4)
        let decoded = try SomaTrack.decode(document: doc, binary: data)
        #expect(decoded.rootTranslation == track.rootTranslation)
        // Decode renormalises quaternions, so allow float rounding.
        #expect(zip(decoded.jointRotations, track.jointRotations).allSatisfy { abs($0 - $1) < 1e-6 })
        #expect(decoded.jointRotations.count == track.jointRotations.count)
        #expect(decoded.restOffsetsAreApproximate == false)
        #expect(decoded.provenance == .estimated)
    }

    @Test func inlineNestedArraysDecode() throws {
        let text = """
        {"schema_version":"soma_track_77j/1.0","provenance":"estimated","joint_names":["Hips","Spine"],"parent_indices":[-1,0],
         "frame_count":2,"binary_file":null,
         "layout":{"root_translation_m":{"offset":0,"shape":[2,3],"dtype":"float32"},
                   "root_rotation_quat_xyzw":{"offset":24,"shape":[2,4],"dtype":"float32"},
                   "joint_rotations_quat_xyzw":{"offset":56,"shape":[2,2,4],"dtype":"float32"},
                   "joint_occlusion_prob":{"offset":120,"shape":[2,2],"dtype":"float32"},
                   "com_world_m":{"offset":136,"shape":[2,3],"dtype":"float32"}},
         "inline":{"root_translation_m":[[0,1,0],[0,1,1]],"root_rotation_quat_xyzw":[[0,0,0,1],[0,0,0,1]],
                   "joint_rotations_quat_xyzw":[[[0,0,0,1],[0,0,0,1]],[[0,0,0,1],[0,0,0,1]]],
                   "joint_occlusion_prob":[[0,1.5],[0.2,-1]],"com_world_m":[[0,1,0],[0,1,1]]}}
        """
        let doc = try JSONDecoder().decode(SomaTrackDocument.self, from: Data(text.utf8))
        let t = try SomaTrack.decode(document: doc, binary: nil)
        #expect(t.frameCount == 2)
        #expect(t.restOffsetsAreApproximate)
        #expect(t.jointOcclusion == [0, 1, 0.2, 0])
        let pose = t.pose(lower: 1)
        #expect(pose.positions[0] == SIMD3(0, 1, 1))
        #expect(pose.positions[1].y > 1)
    }

    @Test func rejectsOutOfBoundsAndBadLayouts() throws {
        let (doc, data) = document(binary: true)
        var bad = doc
        bad.layout["com_world_m"]!.offset = data.count - 4
        #expect(throws: SomaTrackError.outOfBounds(name: "com_world_m")) { try SomaTrack.decode(document: bad, binary: data) }
        bad = doc
        bad.layout["com_world_m"]!.offset = -8
        #expect(throws: SomaTrackError.outOfBounds(name: "com_world_m")) { try SomaTrack.decode(document: bad, binary: data) }
        bad = doc
        bad.layout["root_translation_m"]!.dtype = "float64"
        #expect(throws: SomaTrackError.badDType(name: "root_translation_m", dtype: "float64")) { try SomaTrack.decode(document: bad, binary: data) }
        bad = doc
        bad.layout["joint_occlusion_prob"]!.shape = [track.frameCount, 3]
        #expect(throws: SomaTrackError.self) { try SomaTrack.decode(document: bad, binary: data) }
        bad = doc
        bad.layout.removeValue(forKey: "com_world_m")
        #expect(throws: SomaTrackError.missingArray("com_world_m")) { try SomaTrack.decode(document: bad, binary: data) }
        #expect(throws: SomaTrackError.noData) { try SomaTrack.decode(document: doc, binary: nil) }
        bad = doc
        bad.parentIndices[3] = 7
        #expect(throws: SomaTrackError.self) { try SomaTrack.decode(document: bad, binary: data) }
        bad = doc
        bad.jointNames[2] = bad.jointNames[1]
        #expect(throws: SomaTrackError.self) { try SomaTrack.decode(document: bad, binary: data) }
        bad = doc
        bad.schemaVersion = "soma_track_77j/9"
        #expect(throws: SomaTrackError.unsupportedSchema("soma_track_77j/9")) { try SomaTrack.decode(document: bad, binary: data) }
        #expect(TensorSlice(offset: 0, shape: [Int.max, 4]).elementCount == nil)
        #expect(TensorSlice(offset: 0, shape: [-1, 4]).elementCount == nil)
    }

    @Test func rejectsZeroQuaternionsAndNaN() {
        var rot = track.rootRotation
        rot[0] = 0; rot[1] = 0; rot[2] = 0; rot[3] = 0
        #expect(throws: SomaTrackError.badQuaternion(name: "root_rotation_quat_xyzw", index: 0)) {
            try SomaTrack(jointNames: track.jointNames, parentIndices: track.parentIndices, frameCount: track.frameCount,
                          rootTranslation: track.rootTranslation, rootRotation: rot, jointRotations: track.jointRotations,
                          jointOcclusion: track.jointOcclusion, comWorld: track.comWorld, restOffsets: nil, provenance: .estimated)
        }
        var com = track.comWorld
        com[5] = .nan
        #expect(throws: SomaTrackError.nonFinite(name: "com_world_m")) {
            try SomaTrack(jointNames: track.jointNames, parentIndices: track.parentIndices, frameCount: track.frameCount,
                          rootTranslation: track.rootTranslation, rootRotation: track.rootRotation, jointRotations: track.jointRotations,
                          jointOcclusion: track.jointOcclusion, comWorld: com, restOffsets: nil, provenance: .estimated)
        }
    }

    @Test func forwardKinematicsKeepsBoneLengths() {
        for f in [0, 100, track.frameCount - 1] {
            let pose = track.pose(lower: f)
            for k in 1..<track.jointCount {
                let length = simd_distance(pose.positions[k], pose.positions[track.parentIndices[k]])
                #expect(approx(length, simd_length(track.restOffsets[k]), 1e-4))
            }
        }
        let a = track.pose(lower: 10), b = track.pose(lower: 11)
        let mid = track.pose(lower: 10, upper: 11, alpha: 0.5)
        #expect(simd_distance(mid.positions[0], (a.positions[0] + b.positions[0]) / 2) < 1e-4)
        #expect(track.pose(lower: 10, upper: 11, alpha: 0) == a)
        #expect(track.pose(lower: -5).positions[0] == track.pose(lower: 0).positions[0])
    }

    @Test func jointRolesAcrossNamingStyles() throws {
        let mixamo = ["Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot", "Spine", "LeftShoulder", "LeftArm", "RightShoulder", "RightArm"]
        let r = try #require(JointRoles(jointNames: mixamo))
        #expect(mixamo[r.leftShoulder] == "LeftArm")
        #expect(mixamo[r.rightHip] == "RightUpLeg")
        #expect(mixamo[r.leftFoot] == "LeftFoot")
        let map = JointRoles.mirrorMap(for: mixamo)
        #expect(mixamo[map[mixamo.firstIndex(of: "LeftArm")!]] == "RightArm")
        #expect(map[0] == 0)
        let paths = ["root/hips", "root/hips/l_hip", "root/hips/r_hip", "root/l_shoulder", "root/r_shoulder", "root/l_ankle", "root/r_ankle"]
        #expect(JointRoles(jointNames: paths) != nil)
        #expect(JointRoles(jointNames: ["a", "b"]) == nil)
        let offsets = RestOffsetHeuristic.offsets(for: mixamo)
        #expect(offsets[0] == .zero)
        #expect(offsets[1].x > 0 && offsets[4].x < 0)
        #expect(offsets[2].y < -0.3)
    }
}

@Suite("Bundle loading and path safety")
struct BundleLoaderTests {
    let demo = SyntheticDemoBundleFactory.make()

    @Test(arguments: [true, false])
    func writeThenLoad(binary: Bool) throws {
        let dir = try TestPaths.tempDir("bundle")
        defer { try? FileManager.default.removeItem(at: dir) }
        try SceneBundleWriter.write(demo.bundle, to: dir, binaryTrack: binary)
        let loaded = try SceneBundleLoader.load(from: dir)
        #expect(loaded.timeline == demo.bundle.timeline)
        #expect(loaded.track.rootTranslation == demo.bundle.track.rootTranslation)
        #expect(loaded.turns == demo.bundle.turns)
        #expect(loaded.imu == demo.bundle.imu)
        #expect(loaded.display == demo.bundle.display)
        #expect(loaded.track.restOffsetsAreApproximate == false)
        let viaManifest = try SceneBundleLoader.load(from: dir.appendingPathComponent("manifest.json"))
        #expect(viaManifest.manifest == loaded.manifest)
    }

    func writtenBundle() throws -> URL {
        let dir = try TestPaths.tempDir("bundle")
        try SceneBundleWriter.write(demo.bundle, to: dir)
        return dir
    }

    func editManifest(_ dir: URL, _ edit: (inout [String: Any]) -> Void) throws {
        let url = dir.appendingPathComponent("manifest.json")
        var obj = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        edit(&obj)
        try JSONSerialization.data(withJSONObject: obj).write(to: url)
    }

    @Test(arguments: ["../secret.json", "/etc/hosts", "a/../../b.json", "", "~/x.json", "x\\..\\y", "./turns.json", "a//b"])
    func rejectsUnsafeAssetPaths(path: String) throws {
        let dir = try writtenBundle()
        defer { try? FileManager.default.removeItem(at: dir) }
        try editManifest(dir) { obj in
            var assets = obj["assets"] as! [String: Any]
            assets["turns"] = path
            obj["assets"] = assets
        }
        #expect(throws: SceneBundleError.unsafePath(path)) { try SceneBundleLoader.load(from: dir) }
    }

    @Test func rejectsSymlinkEscape() throws {
        let dir = try writtenBundle()
        let outside = try TestPaths.tempDir("outside")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }
        let turns = dir.appendingPathComponent("turns.json")
        try FileManager.default.moveItem(at: turns, to: outside.appendingPathComponent("turns.json"))
        try FileManager.default.createSymbolicLink(at: turns, withDestinationURL: outside.appendingPathComponent("turns.json"))
        #expect(throws: SceneBundleError.unsafePath("turns.json")) { try SceneBundleLoader.load(from: dir) }
    }

    @Test func rejectsUnsafeVideoNameWithoutFailing() throws {
        let dir = try writtenBundle()
        defer { try? FileManager.default.removeItem(at: dir) }
        try editManifest(dir) { $0["video_filename"] = "../../clip.mov" }
        let b = try SceneBundleLoader.load(from: dir)
        #expect(b.videoURL == nil)
        #expect(b.warnings.contains { $0.contains("clip.mov") })
    }

    @Test func reportsMissingAndInconsistentFiles() throws {
        let dir = try writtenBundle()
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.removeItem(at: dir.appendingPathComponent("imu_g25.json"))
        #expect(throws: SceneBundleError.missingFile("imu_g25.json")) { try SceneBundleLoader.load(from: dir) }

        let dir2 = try writtenBundle()
        defer { try? FileManager.default.removeItem(at: dir2) }
        let tl = FrameTimelineDocument(ptsSeconds: Array(demo.bundle.timeline.ptsSeconds.dropLast()), sourceState: .simulated)
        try JSONEncoder().encode(tl).write(to: dir2.appendingPathComponent("frame_timeline.json"))
        #expect(throws: SceneBundleError.self) { try SceneBundleLoader.load(from: dir2) }

        let dir3 = try writtenBundle()
        defer { try? FileManager.default.removeItem(at: dir3) }
        try editManifest(dir3) { $0["duration_s"] = 3.0 }
        #expect(throws: SceneBundleError.inconsistent("frame timestamps run past duration_s")) { try SceneBundleLoader.load(from: dir3) }

        let dir4 = try writtenBundle()
        defer { try? FileManager.default.removeItem(at: dir4) }
        try editManifest(dir4) { obj in
            var assets = obj["assets"] as! [String: Any]
            assets["terrain_plinth_usdz"] = "diorama.usdz"
            obj["assets"] = assets
        }
        let b = try SceneBundleLoader.load(from: dir4)
        #expect(b.terrainPlinthURL == nil)
        #expect(b.warnings.contains { $0.contains("diorama.usdz") })
    }

    @Test func rejectsBadTurnsAndIMU() throws {
        let dir = try writtenBundle()
        defer { try? FileManager.default.removeItem(at: dir) }
        var turns = demo.bundle.turns
        turns.turns[1].apexS = turns.turns[1].endS + 1
        try JSONEncoder().encode(turns).write(to: dir.appendingPathComponent("turns.json"))
        #expect(throws: SceneBundleError.self) { try SceneBundleLoader.load(from: dir) }
        try JSONEncoder().encode(demo.bundle.turns).write(to: dir.appendingPathComponent("turns.json"))
        var imu = demo.bundle.imu
        imu.timeS[5] = imu.timeS[4]
        try JSONEncoder().encode(imu).write(to: dir.appendingPathComponent("imu_g25.json"))
        #expect(throws: SceneBundleError.invalidIMU("time_s not strictly increasing at 5")) { try SceneBundleLoader.load(from: dir) }
    }

    func zip(_ dir: URL, to zipURL: URL, keepParent: Bool) throws {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        p.arguments = ["-c", "-k"] + (keepParent ? ["--keepParent"] : []) + [dir.path, zipURL.path]
        try p.run()
        p.waitUntilExit()
        #expect(p.terminationStatus == 0)
    }

    @Test(arguments: [true, false])
    func extractsZippedBundle(keepParent: Bool) throws {
        let dir = try writtenBundle()
        let work = try TestPaths.tempDir("zip")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: work)
        }
        let zipURL = work.appendingPathComponent("outboard_scene.zip")
        try zip(dir, to: zipURL, keepParent: keepParent)
        let root = try BundleArchive.extract(zip: zipURL, to: work.appendingPathComponent("out"))
        let b = try SceneBundleLoader.load(from: root)
        #expect(b.track.frameCount == demo.bundle.track.frameCount)
    }

    @Test func refusesArchivesWithSymlinks() throws {
        let dir = try writtenBundle()
        let work = try TestPaths.tempDir("zip")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: work)
        }
        try FileManager.default.createSymbolicLink(atPath: dir.appendingPathComponent("escape").path, withDestinationPath: "/etc")
        let zipURL = work.appendingPathComponent("bad.zip")
        try zip(dir, to: zipURL, keepParent: false)
        #expect(throws: SceneBundleError.unsafePath("escape")) { try BundleArchive.extract(zip: zipURL, to: work.appendingPathComponent("out")) }
    }

    @Test func refusesNonArchives() throws {
        let work = try TestPaths.tempDir("zip")
        defer { try? FileManager.default.removeItem(at: work) }
        let fake = work.appendingPathComponent("fake.zip")
        try Data("not a zip".utf8).write(to: fake)
        #expect(throws: SceneBundleError.self) { try BundleArchive.extract(zip: fake, to: work.appendingPathComponent("out")) }
    }

    @Test func pathSafetyHelpers() {
        #expect(PathSafety.isSafeRelativePath("assets/diorama.usdz"))
        #expect(!PathSafety.isSafeRelativePath("assets/../x"))
        #expect(!PathSafety.isSafeRelativePath("x\0y"))
        #expect(PathSafety.isSafeFileName("outboard_scene.zip"))
        for bad in ["", ".", "..", "a/b", "../x", "a b", "a%2f..", "ü.zip", String(repeating: "a", count: 300)] {
            #expect(!PathSafety.isSafeFileName(bad))
        }
    }
}

@Suite("Synthetic demo")
struct SyntheticDemoTests {
    let demo = SyntheticDemoBundleFactory.make()

    @Test func isHonestlyLabelled() {
        let d = demo.bundle.display
        #expect(demo.bundle.isSynthetic)
        #expect([d.timeline, d.imu, d.imuTimeAlignment, d.lidar, d.pose3D, d.turns, d.coaching].allSatisfy { $0 == .simulated })
        #expect(d.perSkiForce == .unavailable)
        #expect(demo.simulatedTarget.provenance == .simulated)
        #expect(demo.bundle.warnings.isEmpty)
        #expect(demo.bundle.videoURL == nil)
    }

    @Test func clockAndTurnsAreConsistent() throws {
        let tl = demo.bundle.timeline
        #expect(tl.frameCount == 360)
        #expect(tl.lastFrameSeconds <= demo.bundle.manifest.durationS)
        #expect(demo.bundle.track.frameCount == tl.frameCount)
        let turns = demo.bundle.turns.turns
        #expect(turns.map(\.id) == ["T1", "T2", "T3", "T4", "T5", "T6"])
        for t in turns {
            try t.validate()
            #expect(t.peakG! > t.floorG!)
        }
        try demo.bundle.imu.validate()
        #expect(demo.bundle.slopeProfile.steps.count == 6)
        #expect(demo.bundle.slopeProfile.steps.first!.pitchDeg > demo.bundle.slopeProfile.steps.last!.pitchDeg)
    }

    @Test func strongSideHasMoreSeparationAndLoad() throws {
        let b = demo.bundle
        let pair = try #require(MirroredTurnComparator.suggestPair(b.turns.turns))
        #expect(pair.strong.dir == .right)
        #expect(pair.weak.dir == .left)
        let roles = try #require(JointRoles(jointNames: b.track.jointNames))
        func sep(_ turn: TurnEvent) throws -> Float {
            let f = b.timeline.frameIndex(at: turn.startS + 0.1)
            let reading = try #require(SeparationMath.reading(pose: b.track.pose(lower: f), roles: roles, travel: TrackKinematics.travelDirection(track: b.track, frame: f)))
            return abs(reading.separationDeg)
        }
        #expect(try sep(pair.strong) > sep(pair.weak))
    }

    @Test func terrainSitsUnderTheSkier() {
        let t = demo.terrain
        for f in stride(from: 0, to: demo.bundle.track.frameCount, by: 30) {
            let root = demo.bundle.track.rootPosition(frame: f)
            let ground = t.height(x: root.x, z: root.z)
            #expect(root.y - ground > 0.5 && root.y - ground < 1.2)
        }
        #expect(t.radius > 20)
    }
}
