import AppKit
import RealityKit
import simd
import TurnProCompanionCore

enum LaneStyle {
    static func color(_ role: LaneState.Role) -> NSColor {
        switch role {
        case .live: NSColor(white: 0.93, alpha: 1)
        case .ghost: NSColor(calibratedRed: 0.30, green: 0.85, blue: 0.95, alpha: 1)
        case .third: NSColor(calibratedRed: 0.96, green: 0.76, blue: 0.30, alpha: 1)
        }
    }

    static func opacity(_ role: LaneState.Role) -> Float {
        role == .live ? 1 : 0.55
    }
}

/// A stick figure: a sphere per joint, a box per bone.
@MainActor
final class StickFigure {
    let root = Entity()
    private var joints: [ModelEntity] = []
    private var bones: [(child: Int, parent: Int, entity: ModelEntity)] = []
    private let role: LaneState.Role

    init(parents: [Int], role: LaneState.Role) {
        self.role = role
        var material = SimpleMaterial(color: LaneStyle.color(role), roughness: 0.6, isMetallic: false)
        if role != .live { material.color = .init(tint: LaneStyle.color(role).withAlphaComponent(0.7)) }
        let jointMesh = MeshResource.generateSphere(radius: 0.035)
        let boneMesh = MeshResource.generateBox(size: SIMD3(0.045, 1, 0.045))
        for _ in parents.indices {
            let e = ModelEntity(mesh: jointMesh, materials: [material])
            root.addChild(e)
            joints.append(e)
        }
        for (child, parent) in parents.enumerated() where parent >= 0 {
            let e = ModelEntity(mesh: boneMesh, materials: [material])
            root.addChild(e)
            bones.append((child, parent, e))
        }
        root.components.set(OpacityComponent(opacity: LaneStyle.opacity(role)))
    }

    func update(_ pose: SkeletonPose) {
        for (i, e) in joints.enumerated() {
            e.position = pose.positions[i]
            // Joints the pose model could not see fade, so hidden legs read as uncertain.
            e.components.set(OpacityComponent(opacity: 1 - 0.65 * pose.occlusion[i]))
        }
        for bone in bones {
            let a = pose.positions[bone.parent]
            let b = pose.positions[bone.child]
            let d = b - a
            let length = simd_length(d)
            guard length > 1e-4 else { bone.entity.isEnabled = false; continue }
            bone.entity.isEnabled = true
            bone.entity.position = (a + b) / 2
            bone.entity.orientation = simd_quatf(from: SIMD3(0, 1, 0), to: d / length)
            bone.entity.scale = SIMD3(1, length, 1)
            let occ = (pose.occlusion[bone.parent] + pose.occlusion[bone.child]) / 2
            bone.entity.components.set(OpacityComponent(opacity: 1 - 0.65 * occ))
        }
    }
}

/// Owns every entity in the viewport. The view calls `apply` each frame.
@MainActor
final class SceneController {
    let world = Entity()
    let camera = PerspectiveCamera()
    private var live: StickFigure?
    private var ghost: StickFigure?
    private var third: StickFigure?
    private let terrainHolder = Entity()
    private let ribbonHolder = Entity()
    private let hipBar = ModelEntity(mesh: .generateBox(size: SIMD3(1, 0.025, 0.025)), materials: [SimpleMaterial(color: .systemRed, isMetallic: false)])
    private let shoulderBar = ModelEntity(mesh: .generateBox(size: SIMD3(1, 0.025, 0.025)), materials: [SimpleMaterial(color: .systemBlue, isMetallic: false)])
    private let plumb = ModelEntity(mesh: .generateBox(size: SIMD3(0.012, 1, 0.012)), materials: [SimpleMaterial(color: .systemYellow, isMetallic: false)])
    private let comMarker = ModelEntity(mesh: .generateSphere(radius: 0.05), materials: [SimpleMaterial(color: .systemYellow, isMetallic: false)])
    private var rig: ModelEntity?
    private var rigJointMap: [Int: Int] = [:]
    private var generation = -1
    private var loadTask: Task<Void, Never>?

    init() {
        camera.camera.fieldOfViewInDegrees = 35
        world.addChild(camera)
        world.addChild(terrainHolder)
        world.addChild(ribbonHolder)
        for e in [hipBar, shoulderBar, plumb, comMarker] { world.addChild(e) }
        let sun = DirectionalLight()
        sun.light.intensity = 3500
        sun.look(at: .zero, from: SIMD3(20, 40, -10), relativeTo: nil)
        world.addChild(sun)
        let fill = DirectionalLight()
        fill.light.intensity = 900
        fill.look(at: .zero, from: SIMD3(-20, 10, 30), relativeTo: nil)
        world.addChild(fill)
    }

    func apply(model: StudioModel) {
        if generation != model.sceneGeneration {
            generation = model.sceneGeneration
            rebuild(model: model)
        }
        let livePose = model.liveSample().pose
        if let livePose { live?.update(livePose) }
        // Frames without a pose hold placeholder values: draw nothing for them.
        live?.root.isEnabled = rig == nil && livePose != nil
        if let rig {
            rig.isEnabled = livePose != nil
            if livePose != nil { drive(rig: rig, model: model) }
        }

        let ghostLane = model.preset == .mirroredGhost ? model.ghostLane(live: livePose) : nil
        ghost?.root.isEnabled = ghostLane != nil
        if let ghostLane { ghost?.update(ghostLane.pose) }

        let thirdLane = model.preset == .mirroredGhost ? model.thirdLaneState(live: livePose) : nil
        third?.root.isEnabled = thirdLane != nil
        if let thirdLane { third?.update(thirdLane.pose) }

        // Guides from guessed bones would visibly miss a rig mesh.
        let guidesMatchFigure = rig == nil || model.bundle.track.restSource != .guessed
        updateGuides(model: model, pose: guidesMatchFigure ? livePose : nil)
        camera.transform = Transform(matrix: CameraPresetMath.lookAtTransform(model.cameraPose()))
    }

    private func updateGuides(model: StudioModel, pose: SkeletonPose?) {
        let overhead = model.preset == .overheadSeparation
        let side = model.preset == .sideOn90
        hipBar.isEnabled = overhead && model.roles != nil && pose != nil
        shoulderBar.isEnabled = overhead && model.roles != nil && pose != nil
        plumb.isEnabled = side && pose != nil
        comMarker.isEnabled = side && pose != nil
        guard let pose else { return }
        if let roles = model.roles, overhead {
            place(bar: hipBar, from: pose.positions[roles.rightHip], to: pose.positions[roles.leftHip])
            place(bar: shoulderBar, from: pose.positions[roles.rightShoulder], to: pose.positions[roles.leftShoulder])
        }
        if side {
            comMarker.position = pose.com
            let floor: Float
            if let roles = model.roles {
                floor = min(pose.positions[roles.leftFoot].y, pose.positions[roles.rightFoot].y)
            } else {
                floor = pose.com.y - 1
            }
            let h = max(pose.com.y - floor, 0.01)
            plumb.position = SIMD3(pose.com.x, floor + h / 2, pose.com.z)
            plumb.scale = SIMD3(1, h, 1)
        }
    }

    private func place(bar: ModelEntity, from a: SIMD3<Float>, to b: SIMD3<Float>) {
        let d = b - a
        let length = simd_length(d)
        guard length > 1e-4 else { return }
        // Extend past the joints so the axis reads clearly from above.
        bar.position = (a + b) / 2
        bar.orientation = simd_quatf(from: SIMD3(1, 0, 0), to: d / length)
        bar.scale = SIMD3(length * 1.8, 1, 1)
    }

    // MARK: Building

    private func rebuild(model: StudioModel) {
        loadTask?.cancel()
        for figure in [live, ghost, third] { figure?.root.removeFromParent() }
        rig?.removeFromParent()
        rig = nil
        rigJointMap = [:]
        let parents = model.bundle.track.parentIndices
        live = StickFigure(parents: parents, role: .live)
        ghost = StickFigure(parents: parents, role: .ghost)
        if let lane = model.thirdLane {
            third = StickFigure(parents: lane.track.parentIndices, role: .third)
        } else {
            third = nil
        }
        for figure in [live, ghost, third] { if let figure { world.addChild(figure.root) } }

        terrainHolder.children.removeAll()
        ribbonHolder.children.removeAll()
        if let terrain = model.terrain, let mesh = TerrainMesh.make(terrain) {
            var mat = SimpleMaterial(color: NSColor(white: 0.88, alpha: 1), roughness: 0.9, isMetallic: false)
            mat.color = .init(tint: NSColor(white: 0.88, alpha: 1))
            terrainHolder.addChild(ModelEntity(mesh: mesh, materials: [mat]))
        }
        buildRibbon(model: model)

        let plinthURL = model.bundle.terrainPlinthURL
        let rigURL = model.bundle.somaRigURL
        let names = model.bundle.track.jointNames
        let paths = model.bundle.track.usdJointPaths
        guard plinthURL != nil || rigURL != nil else { return }
        let loadGeneration = model.sceneGeneration
        loadTask = Task { @MainActor [weak self, weak model] in
            if let plinthURL, let plinth = try? await Entity(contentsOf: plinthURL) {
                guard let self, !Task.isCancelled else { return }
                self.terrainHolder.addChild(plinth)
            }
            if let rigURL, let loaded = try? await Entity(contentsOf: rigURL) {
                guard let self, !Task.isCancelled else { return }
                if let rest = self.attachRig(loaded, jointNames: names, usdPaths: paths) {
                    model?.applyRigRestOffsets(rest, generation: loadGeneration)
                }
            }
        }
    }

    private func buildRibbon(model: StudioModel) {
        // Root path dropped onto the snow, banded by load so heavy turns stand out.
        let track = model.bundle.track
        let imu = model.bundle.imu
        guard track.frameCount > 2 else { return }
        var bands: [[SIMD3<Float>]] = [[], [], []]
        let gMin = imu.g25.min() ?? 1
        let gMax = max(imu.g25.max() ?? 2, gMin + 0.01)
        let stride = max(track.frameCount / 400, 1)
        var previous: SIMD3<Float>?
        for f in Swift.stride(from: 0, to: track.frameCount, by: stride) {
            // Break the ribbon across frames with no pose.
            guard track.isDrawable(f) else { previous = nil; continue }
            var p = track.rootPosition(frame: f)
            if let terrain = model.terrain {
                p.y = terrain.height(x: p.x, z: p.z) + 0.03
            } else {
                p.y -= 0.9
            }
            if let prev = previous {
                let t = model.timeline.seconds(forFrame: f)
                let g = imu.g25(at: t) ?? gMin
                let band = min(Int(((g - gMin) / (gMax - gMin)) * 3), 2)
                bands[band] += [prev, p]
            }
            previous = p
        }
        let colors: [NSColor] = [.systemTeal, .systemOrange, .systemRed]
        for (i, segments) in bands.enumerated() where !segments.isEmpty {
            if let mesh = RibbonMesh.make(segments: segments, width: 0.35) {
                ribbonHolder.addChild(ModelEntity(mesh: mesh, materials: [UnlitMaterial(color: colors[i])]))
            }
        }
    }

    /// Attaches the rig when its joints line up with the track, and returns
    /// the rig's rest translations keyed by track joint name. As loaded, the
    /// skinned model's joint transforms are the skeleton's rest transforms.
    private func attachRig(_ loaded: Entity, jointNames: [String], usdPaths: [String]?) -> [String: SIMD3<Float>]? {
        guard let model = Self.firstSkinned(in: loaded) else { return nil }
        let rigLeaves = model.jointNames.map { $0.split(separator: "/").last.map(String.init) ?? $0 }
        var map: [Int: Int] = [:]
        for (i, name) in jointNames.enumerated() {
            let wanted = usdPaths?[safe: i] ?? name
            if let r = model.jointNames.firstIndex(of: wanted) {
                map[i] = r
            } else if let r = rigLeaves.firstIndex(of: name) {
                map[i] = r
            }
        }
        // Drive the rig only when most joints line up; otherwise keep the stick figure.
        guard map.count * 2 >= jointNames.count, map[0] != nil else { return nil }
        let restTransforms = model.jointTransforms
        var rest: [String: SIMD3<Float>] = [:]
        for (i, r) in map where i > 0 && r < restTransforms.count {
            rest[jointNames[i]] = restTransforms[r].translation
        }
        rig = model
        rigJointMap = map
        world.addChild(loaded)
        return rest
    }

    /// Same instant as the stick figure: the exact frame when paused, a slerp
    /// between bracketing frames while playing.
    private func drive(rig: ModelEntity, model: StudioModel) {
        let track = model.bundle.track
        let timeline = model.timeline
        let (lower, upper, alpha): (Int, Int, Float)
        if model.isPlaying && timeline.frameCount == track.frameCount {
            (lower, upper, alpha) = timeline.interpolation(at: model.currentTime)
        } else {
            (lower, upper, alpha) = (model.currentFrame, model.currentFrame, 0)
        }
        var transforms = rig.jointTransforms
        for (i, r) in rigJointMap where r < transforms.count {
            transforms[r].rotation = track.localRotation(joint: i, lower: lower, upper: upper, alpha: alpha)
            if i == 0 {
                transforms[r].translation = simd_mix(track.rootPosition(frame: lower), track.rootPosition(frame: upper), SIMD3(repeating: alpha))
            }
        }
        rig.jointTransforms = transforms
    }

    private static func firstSkinned(in entity: Entity) -> ModelEntity? {
        if let m = entity as? ModelEntity, !m.jointNames.isEmpty { return m }
        for child in entity.children {
            if let found = firstSkinned(in: child) { return found }
        }
        return nil
    }
}

extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}

// MARK: - Meshes

@MainActor
enum TerrainMesh {
    /// Height-field top plus vertical skirt walls down to a flat base, so the
    /// plinth reads as a solid block, not a sheet.
    static func make(_ field: TerrainHeightField) -> MeshResource? {
        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        let c = field.columns
        let r = field.rows
        for row in 0..<r {
            for col in 0..<c {
                positions.append(SIMD3(field.originX + Float(col) * field.spacing, field.heights[row * c + col], field.originZ + Float(row) * field.spacing))
            }
        }
        for row in 0..<(r - 1) {
            for col in 0..<(c - 1) {
                let a = UInt32(row * c + col), b = a + 1, d = UInt32((row + 1) * c + col), e = d + 1
                indices += [a, d, b, b, d, e]
            }
        }
        let base = field.minHeight - 6
        func wall(_ edge: [Int]) {
            for k in 0..<(edge.count - 1) {
                let top0 = positions[edge[k]], top1 = positions[edge[k + 1]]
                let start = UInt32(positions.count)
                positions += [top0, top1, SIMD3(top0.x, base, top0.z), SIMD3(top1.x, base, top1.z)]
                indices += [start, start + 2, start + 1, start + 1, start + 2, start + 3]
                indices += [start, start + 1, start + 2, start + 1, start + 3, start + 2]
            }
        }
        wall(Array(0..<c))
        wall(Array(((r - 1) * c)..<(r * c)))
        wall(Array(stride(from: 0, to: r * c, by: c)))
        wall(Array(stride(from: c - 1, to: r * c, by: c)))
        var desc = MeshDescriptor(name: "terrain")
        desc.positions = MeshBuffers.Positions(positions)
        desc.primitives = .triangles(indices)
        return try? MeshResource.generate(from: [desc])
    }
}

@MainActor
enum RibbonMesh {
    /// Flat strips, one quad per segment pair, lying on the snow.
    static func make(segments: [SIMD3<Float>], width: Float) -> MeshResource? {
        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        var i = 0
        while i + 1 < segments.count {
            let a = segments[i], b = segments[i + 1]
            var d = b - a
            d.y = 0
            if simd_length(d) > 1e-4 {
                let side = simd_normalize(simd_cross(SIMD3(0, 1, 0), d)) * (width / 2)
                let s = UInt32(positions.count)
                positions += [a - side, a + side, b - side, b + side]
                indices += [s, s + 2, s + 1, s + 1, s + 2, s + 3, s, s + 1, s + 2, s + 1, s + 3, s + 2]
            }
            i += 2
        }
        guard !positions.isEmpty else { return nil }
        var desc = MeshDescriptor(name: "ribbon")
        desc.positions = MeshBuffers.Positions(positions)
        desc.primitives = .triangles(indices)
        return try? MeshResource.generate(from: [desc])
    }
}
