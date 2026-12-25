"""Four-state provenance vocabulary (five values including `unavailable`).

The values match `$defs/provenance` in `schema/outboard_scene_1_0.schema.json`.
Rank orders how much a value claims. A derived quantity can never claim more
than its weakest input, and no layer may raise a state it was handed.

`simulated` ranks below `interpreted`: anything computed from simulated input is
itself simulated, never estimated or measured.
"""

from __future__ import annotations

import enum
from typing import Iterable, Mapping


class Provenance(str, enum.Enum):
    MEASURED = "measured"
    ESTIMATED = "estimated"
    INTERPRETED = "interpreted"
    SIMULATED = "simulated"
    UNAVAILABLE = "unavailable"

    def __str__(self) -> str:  # json-friendly
        return self.value


_RANK = {
    Provenance.MEASURED: 4,
    Provenance.ESTIMATED: 3,
    Provenance.INTERPRETED: 2,
    Provenance.SIMULATED: 1,
    Provenance.UNAVAILABLE: 0,
}

#: Manifest keys required by `provenance` in the outboard_scene/1.0 schema.
MANIFEST_KEYS = ("imu", "lidar", "pose_3d", "turns", "coaching", "per_ski_force")


class ProvenanceError(ValueError):
    """Raised when a provenance value is unknown or would be upgraded."""


def parse(value: "Provenance | str") -> Provenance:
    if isinstance(value, Provenance):
        return value
    try:
        return Provenance(value)
    except ValueError:
        allowed = ", ".join(p.value for p in Provenance)
        raise ProvenanceError(f"unknown provenance {value!r}; allowed: {allowed}") from None


def rank(value: "Provenance | str") -> int:
    return _RANK[parse(value)]


def combine(*values: "Provenance | str") -> Provenance:
    """Provenance of a quantity derived from all `values`: the weakest one wins."""
    if not values:
        raise ProvenanceError("combine() needs at least one provenance value")
    parsed = [parse(v) for v in values]
    return min(parsed, key=lambda p: _RANK[p])


def enforce_non_upgrade(previous: "Provenance | str", proposed: "Provenance | str", *, field: str = "value") -> Provenance:
    """Return `proposed` if it claims no more than `previous`, else raise."""
    prev, new = parse(previous), parse(proposed)
    if _RANK[new] > _RANK[prev]:
        raise ProvenanceError(
            f"provenance upgrade refused for {field}: {prev.value} -> {new.value}"
        )
    return new


def enforce_mapping_non_upgrade(previous: Mapping[str, str], proposed: Mapping[str, str]) -> dict:
    """Check every key in `previous` against `proposed`; keys may not disappear."""
    out = {}
    for key, prev in previous.items():
        if key not in proposed:
            raise ProvenanceError(f"provenance key {key!r} was dropped")
        out[key] = enforce_non_upgrade(prev, proposed[key], field=key).value
    for key, value in proposed.items():
        if key not in out:
            out[key] = parse(value).value
    return out


def per_ski_force_state(*, dual_foot_force_sensors: bool = False) -> Provenance:
    """Per-ski force % is only knowable with a force sensor under each foot.

    This CLI ingests no foot force sensors, so every caller in this package
    passes the default and gets `unavailable`.
    """
    return Provenance.MEASURED if dual_foot_force_sensors else Provenance.UNAVAILABLE


def check_manifest_provenance(prov: Mapping[str, str], *, dual_foot_force_sensors: bool = False) -> list[str]:
    """Return human-readable problems with a manifest provenance block."""
    problems: list[str] = []
    for key in MANIFEST_KEYS:
        if key not in prov:
            problems.append(f"provenance.{key} is missing")
            continue
        try:
            parse(prov[key])
        except ProvenanceError as exc:
            problems.append(f"provenance.{key}: {exc}")
    psf = prov.get("per_ski_force")
    if psf is not None and psf != Provenance.UNAVAILABLE.value and not dual_foot_force_sensors:
        problems.append(
            "provenance.per_ski_force must be 'unavailable' without dual-foot force sensors "
            f"(got {psf!r})"
        )
    return problems


def weakest(values: Iterable["Provenance | str"]) -> Provenance:
    return combine(*list(values))
