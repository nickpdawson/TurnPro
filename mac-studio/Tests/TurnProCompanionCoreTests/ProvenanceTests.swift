import Foundation
import Testing
@testable import TurnProCompanionCore

@Suite("Four-state provenance")
struct ProvenanceTests {
    @Test func strengthOrder() {
        #expect(ProvenanceState.measured > .estimated)
        #expect(ProvenanceState.estimated > .interpreted)
        #expect(ProvenanceState.interpreted > .simulated)
        #expect(ProvenanceState.simulated > .unavailable)
        #expect(ProvenanceState.weakest(.measured, .simulated, .estimated) == .simulated)
        #expect(ProvenanceState.weakest([]) == .unavailable)
    }

    @Test func transitionNeverUpgrades() throws {
        for from in ProvenanceState.allCases {
            for to in ProvenanceState.allCases {
                if to > from {
                    #expect(throws: ProvenanceError.upgradeRefused(layer: "x", from: from, to: to)) {
                        try FourStateProvenance.transition(layer: "x", from: from, to: to)
                    }
                } else {
                    #expect(try FourStateProvenance.transition(layer: "x", from: from, to: to) == to)
                }
                #expect(FourStateProvenance.reconcile(manifest: from, file: to) <= from)
                #expect(FourStateProvenance.reconcile(manifest: from, file: to) <= to)
            }
        }
    }

    @Test func perSkiForceStaysUnavailable() {
        for claimed in ProvenanceState.allCases {
            #expect(FourStateProvenance.perSkiForceDisplayState(claimed: claimed) == .unavailable)
            if claimed != .unavailable {
                #expect(throws: ProvenanceError.perSkiForceMustBeUnavailable(claimed: claimed)) {
                    try FourStateProvenance.validatePerSkiForce(claimed)
                }
            }
        }
        #expect(FourStateProvenance.perSkiForceDisplayState(claimed: .measured, hasDualFootForceSensors: true) == .measured)
    }

    func bundle(manifest: ManifestProvenance, track: ProvenanceState = .estimated, imu: ProvenanceState = .measured, turns: ProvenanceState = .estimated, alignment: ProvenanceState? = nil) throws -> OutboardSceneBundle {
        let demo = SyntheticDemoBundleFactory.make().bundle
        var m = demo.manifest
        m.provenance = manifest
        let t = demo.track
        let track = try SomaTrack(
            jointNames: t.jointNames, parentIndices: t.parentIndices, frameCount: t.frameCount,
            rootTranslation: t.rootTranslation, rootRotation: t.rootRotation, jointRotations: t.jointRotations,
            jointOcclusion: t.jointOcclusion, comWorld: t.comWorld, restOffsets: t.restOffsets, provenance: track
        )
        var imuDoc = demo.imu
        imuDoc.provenance = imu
        imuDoc.timeAlignment = alignment.map { IMUTimeAlignment(state: $0) }
        var turnsDoc = demo.turns
        turnsDoc.provenance = turns
        return OutboardSceneBundle(rootURL: nil, manifest: m, timeline: demo.timeline, track: track, imu: imuDoc, turns: turnsDoc)
    }

    @Test func bundleShowsTheWeakerClaim() throws {
        let strongManifest = ManifestProvenance(imu: .measured, lidar: .estimated, pose3D: .measured, turns: .measured, coaching: .measured, perSkiForce: .measured)
        let b = try bundle(manifest: strongManifest, track: .estimated, imu: .simulated, turns: .interpreted, alignment: .estimated)
        #expect(b.display.pose3D == .estimated)
        #expect(b.display.imu == .simulated)
        #expect(b.display.imuTimeAlignment == .simulated)
        #expect(b.display.turns == .interpreted)
        #expect(b.display.coaching == .interpreted)
        #expect(b.display.perSkiForce == .unavailable)
        #expect(b.warnings.contains { $0.hasPrefix("per_ski_force") })
        #expect(b.warnings.contains { $0.hasPrefix("pose_3d") })

        // A file claiming more than the manifest never raises the display.
        let weakManifest = ManifestProvenance(imu: .estimated, lidar: .unavailable, pose3D: .simulated, turns: .simulated, coaching: .interpreted, perSkiForce: .unavailable)
        let c = try bundle(manifest: weakManifest, track: .measured, imu: .measured, turns: .measured, alignment: .measured)
        #expect(c.display.pose3D == .simulated)
        #expect(c.display.imu == .estimated)
        #expect(c.display.imuTimeAlignment == .estimated)
        #expect(c.display.turns == .simulated)
        #expect(c.display.lidar == .unavailable)
        #expect(c.slopeProfile.provenance == .unavailable)
        #expect(c.slopeProfile.pitchDeg(at: 3) == nil)
    }

    @Test func serverProvenanceOnlyLowers() throws {
        var b = try bundle(manifest: ManifestProvenance(imu: .measured, lidar: .estimated, pose3D: .estimated, turns: .estimated, coaching: .interpreted, perSkiForce: .unavailable))
        let before = b.display
        b.foldServerProvenance(ManifestProvenance(imu: .measured, lidar: .measured, pose3D: .measured, turns: .measured, coaching: .measured, perSkiForce: .measured))
        #expect(b.display == before)
        b.foldServerProvenance(ManifestProvenance(imu: .estimated, lidar: .unavailable, pose3D: .simulated, turns: .estimated, coaching: .interpreted, perSkiForce: .unavailable))
        #expect(b.display.imu == .estimated)
        #expect(b.display.lidar == .unavailable)
        #expect(b.display.pose3D == .simulated)
        #expect(b.warnings.last?.contains("weaker") == true)
    }

    @Test func comparisonLanesCannotOutrankSources() {
        #expect(ReferenceLaneKind.simulatedTarget.provenance == .simulated)
        #expect(ReferenceLaneKind.simulatedTarget.badge == "SIMULATED TARGET")
        #expect(ReferenceLaneKind.referenceClip(source: .measured).provenance == .estimated)
        #expect(ReferenceLaneKind.referenceClip(source: .simulated).provenance == .simulated)
        #expect(ReferenceLaneKind.referenceClip(source: .estimated).badge == "REFERENCE CLIP")
        #expect(ReferenceLaneKind.referenceClip(pose: .estimated, turns: .interpreted).provenance == .interpreted)
        for p in ProvenanceState.allCases {
            for t in ProvenanceState.allCases {
                let g = MirroredTurnComparator.ghostProvenance(pose3D: p, turns: t)
                #expect(g <= p && g <= t && g <= .interpreted)
            }
        }
    }

    @Test func badgeTitles() {
        #expect(ProvenanceState.allCases.map(\.badgeTitle) == ["Measured", "Estimated", "Interpreted", "Simulated", "Unavailable"])
    }
}
