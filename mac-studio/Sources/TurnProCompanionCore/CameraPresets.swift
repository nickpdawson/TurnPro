import Foundation
import simd

/// The right-pane camera presets. Each one shows an angle the slope camera
/// could not shoot. Keys 1-4 select them.
public enum StudioCameraPreset: Int, CaseIterable, Sendable, Identifiable {
    case overheadSeparation = 1
    case sideOn90 = 2
    case mirroredGhost = 3
    case mountainAtlas = 4

    public var id: Int { rawValue }

    public var title: String {
        switch self {
        case .overheadSeparation: "Overhead"
        case .sideOn90: "Side-on 90°"
        case .mirroredGhost: "Mirrored ghost"
        case .mountainAtlas: "Mountain atlas"
        }
    }

    public var caption: String {
        switch self {
        case .overheadSeparation: "Upper vs lower body separation from above"
        case .sideOn90: "True profile across the ski line, fore/aft over the slope"
        case .mirroredGhost: "Strong turn mirrored onto the weak turn"
        case .mountainAtlas: "Run on the LiDAR relief plinth"
        }
    }

    public var keyEquivalent: Character { Character(String(rawValue)) }
}

public struct CameraPose: Sendable, Equatable {
    public var eye: SIMD3<Float>
    public var target: SIMD3<Float>
    public var up: SIMD3<Float>
}

public enum CameraPresetMath {
    /// Camera pose for a preset. `focus` is the skier's root, `travel` the
    /// horizontal travel direction, `sceneCenter`/`sceneRadius` bound the run
    /// for the atlas view. `zoom` scales the distance (1 = default).
    public static func pose(
        for preset: StudioCameraPreset,
        focus: SIMD3<Float>,
        travel: SIMD3<Float>,
        sceneCenter: SIMD3<Float>,
        sceneRadius: Float,
        zoom: Float = 1,
        orbitYawDeg: Float = 0
    ) -> CameraPose {
        let up = SceneAxes.up
        var flat = SIMD3<Float>(travel.x, 0, travel.z)
        flat = simd_length(flat) > 1e-5 ? simd_normalize(flat) : SIMD3<Float>(0, 0, 1)
        let lateral = simd_normalize(simd_cross(up, flat))
        let z = max(zoom, 0.1)
        switch preset {
        case .overheadSeparation:
            // Straight down; travel points up the screen.
            return CameraPose(eye: focus + up * (4.5 * z), target: focus, up: flat)
        case .sideOn90:
            // On the lateral axis, level with the pelvis: the line of sight is
            // perpendicular to the ski line.
            return CameraPose(eye: focus + lateral * (5.0 * z), target: focus, up: up)
        case .mirroredGhost:
            // From downhill, facing the skier, slightly raised: both figures
            // sit side by side across the fall line.
            return CameraPose(eye: focus + flat * (5.5 * z) + up * (1.4 * z), target: focus + up * 0.2, up: up)
        case .mountainAtlas:
            let yaw = orbitYawDeg * .pi / 180
            let dir = simd_normalize(SIMD3<Float>(cos(yaw + .pi / 4), 0.75, sin(yaw + .pi / 4)))
            let r = max(sceneRadius, 5)
            return CameraPose(eye: sceneCenter + dir * (r * 1.9 * z), target: sceneCenter, up: up)
        }
    }

    /// World transform for a camera at `pose` looking down its -Z axis.
    public static func lookAtTransform(_ pose: CameraPose) -> simd_float4x4 {
        let forward = simd_normalize(pose.target - pose.eye)
        var right = simd_cross(forward, pose.up)
        if simd_length(right) < 1e-5 {
            right = simd_cross(forward, SIMD3<Float>(0, 0, 1))
        }
        right = simd_normalize(right)
        let up = simd_cross(right, forward)
        return simd_float4x4(columns: (
            SIMD4<Float>(right, 0),
            SIMD4<Float>(up, 0),
            SIMD4<Float>(-forward, 0),
            SIMD4<Float>(pose.eye, 1)
        ))
    }
}
