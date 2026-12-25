import Foundation

/// The provenance vocabulary from `outboard_scene/1.0` (`$defs/provenance`).
///
/// Strength order, strongest first: measured, estimated, interpreted,
/// simulated, unavailable. A layer may report a weaker state than its input,
/// never a stronger one.
public enum ProvenanceState: String, Codable, Sendable, CaseIterable, Comparable, Hashable {
    case measured
    case estimated
    case interpreted
    case simulated
    case unavailable

    /// Higher is stronger evidence.
    public var strength: Int {
        switch self {
        case .measured: 4
        case .estimated: 3
        case .interpreted: 2
        case .simulated: 1
        case .unavailable: 0
        }
    }

    public static func < (lhs: ProvenanceState, rhs: ProvenanceState) -> Bool {
        lhs.strength < rhs.strength
    }

    /// Instructor-facing badge text.
    public var badgeTitle: String {
        switch self {
        case .measured: "Measured"
        case .estimated: "Estimated"
        case .interpreted: "Interpreted"
        case .simulated: "Simulated"
        case .unavailable: "Unavailable"
        }
    }

    /// The weakest of the given states. Combining inputs can only lower a state.
    public static func weakest(_ states: ProvenanceState...) -> ProvenanceState {
        weakest(states)
    }

    public static func weakest<S: Sequence>(_ states: S) -> ProvenanceState where S.Element == ProvenanceState {
        states.min() ?? .unavailable
    }
}

public enum ProvenanceError: Error, Equatable, Sendable {
    case upgradeRefused(layer: String, from: ProvenanceState, to: ProvenanceState)
    case perSkiForceMustBeUnavailable(claimed: ProvenanceState)
}

/// The non-upgrade invariant. Every place that changes a displayed state goes
/// through here.
public enum FourStateProvenance {
    /// Returns `proposed` when it is the same or weaker than `current`;
    /// throws when it would upgrade.
    public static func transition(
        layer: String,
        from current: ProvenanceState,
        to proposed: ProvenanceState
    ) throws -> ProvenanceState {
        guard proposed <= current else {
            throw ProvenanceError.upgradeRefused(layer: layer, from: current, to: proposed)
        }
        return proposed
    }

    /// The state to show for a layer whose source file and manifest disagree:
    /// always the weaker one.
    public static func reconcile(manifest: ProvenanceState, file: ProvenanceState) -> ProvenanceState {
        ProvenanceState.weakest(manifest, file)
    }

    /// Per-ski force `%` needs dual-foot force sensors. The studio has no input
    /// path for them, so it always shows `unavailable` and only reports what the
    /// bundle claimed.
    public static func perSkiForceDisplayState(
        claimed: ProvenanceState,
        hasDualFootForceSensors: Bool = false
    ) -> ProvenanceState {
        hasDualFootForceSensors ? claimed : .unavailable
    }

    /// Strict check used where a claim must be refused outright.
    public static func validatePerSkiForce(
        _ claimed: ProvenanceState,
        hasDualFootForceSensors: Bool = false
    ) throws {
        if !hasDualFootForceSensors && claimed != .unavailable {
            throw ProvenanceError.perSkiForceMustBeUnavailable(claimed: claimed)
        }
    }
}
