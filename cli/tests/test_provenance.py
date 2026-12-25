import pytest

from turnpro_companion.provenance import (MANIFEST_KEYS, Provenance, ProvenanceError, check_manifest_provenance,
                                          combine, enforce_mapping_non_upgrade, enforce_non_upgrade,
                                          per_ski_force_state)


def test_values_match_schema_enum(repo_schema):
    assert sorted(p.value for p in Provenance) == sorted(repo_schema["$defs"]["provenance"]["enum"])
    assert tuple(MANIFEST_KEYS) == tuple(repo_schema["properties"]["provenance"]["required"])


def test_combine_takes_weakest():
    assert combine("measured", "estimated") == Provenance.ESTIMATED
    assert combine("measured", "measured") == Provenance.MEASURED
    assert combine("estimated", "simulated") == Provenance.SIMULATED
    assert combine("interpreted", "simulated") == Provenance.SIMULATED
    assert combine("measured", "unavailable") == Provenance.UNAVAILABLE
    with pytest.raises(ProvenanceError):
        combine()
    with pytest.raises(ProvenanceError):
        combine("guessed")


@pytest.mark.parametrize("prev,new", [
    ("estimated", "measured"), ("simulated", "estimated"), ("unavailable", "measured"),
    ("interpreted", "estimated"), ("unavailable", "simulated"),
])
def test_upgrades_are_refused(prev, new):
    with pytest.raises(ProvenanceError):
        enforce_non_upgrade(prev, new)


@pytest.mark.parametrize("prev,new", [("measured", "estimated"), ("estimated", "estimated"), ("estimated", "unavailable")])
def test_downgrades_and_equal_are_allowed(prev, new):
    assert enforce_non_upgrade(prev, new).value == new


def test_mapping_non_upgrade():
    prev = {"imu": "measured", "pose_3d": "estimated"}
    assert enforce_mapping_non_upgrade(prev, {"imu": "measured", "pose_3d": "unavailable"})["pose_3d"] == "unavailable"
    with pytest.raises(ProvenanceError):
        enforce_mapping_non_upgrade(prev, {"imu": "measured", "pose_3d": "measured"})
    with pytest.raises(ProvenanceError):
        enforce_mapping_non_upgrade(prev, {"imu": "measured"})


def test_per_ski_force_locked_without_sensors():
    assert per_ski_force_state() == Provenance.UNAVAILABLE
    block = {k: "estimated" for k in MANIFEST_KEYS}
    problems = check_manifest_provenance(block)
    assert any("per_ski_force" in p for p in problems)
    block["per_ski_force"] = "unavailable"
    assert check_manifest_provenance(block) == []
    block["per_ski_force"] = "measured"
    assert check_manifest_provenance(block, dual_foot_force_sensors=True) == []
