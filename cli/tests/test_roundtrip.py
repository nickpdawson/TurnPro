import json
import shutil
import zipfile
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from turnpro_companion.bundle import load_schema, read_track, summarize, validate_scene, write_zip
from turnpro_companion.cli import main
from turnpro_companion.timeline import FrameTimeline

from conftest import REPO_SCHEMA


def _copy(scene: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "copy"
    shutil.copytree(scene, dst)
    return dst


def _edit(path: Path, fn) -> None:
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj))


def test_packaged_schema_matches_repo_schema():
    assert load_schema() == json.loads(REPO_SCHEMA.read_text())


def test_manifest_validates_against_repo_schema(synthetic_scene, repo_schema):
    manifest = json.loads((synthetic_scene / "manifest.json").read_text())
    jsonschema.Draft202012Validator(repo_schema).validate(manifest)
    assert manifest["provenance"]["per_ski_force"] == "unavailable"
    assert manifest["provenance"]["pose_3d"] == "simulated"
    assert manifest["provenance"]["coaching"] == "unavailable"
    assert manifest["exports"]["include_audio"] is False
    assert manifest["slope_correction"]["applied"] is True
    assert manifest["engine"]["soma"]["identity_coeffs_zeroed"] is True
    assert manifest["engine"]["soma"]["contact_ik_disabled"] is True


def test_full_round_trip(synthetic_scene, tmp_path, capsys):
    assert validate_scene(synthetic_scene) == []
    z = write_zip(synthetic_scene, tmp_path / "scene.zip")
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    assert names[0] == "manifest.json" and all("/" not in n for n in names)
    assert {"frame_timeline.json", "soma_track_77j.json", "imu_g25.json", "turns.json", "diorama.usdz"} <= set(names)
    assert main(["validate-scene", str(z)]) == 0
    capsys.readouterr()
    assert main(["inspect", str(z), "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert s == summarize(z)
    assert s["frames"] == len(FrameTimeline.load(synthetic_scene / "frame_timeline.json"))
    assert s["track"]["joints"] == 77 and len(s["turns"]) >= 2
    out = tmp_path / "cmp.json"
    t1, t2 = s["turns"][0]["id"], s["turns"][1]["id"]
    assert main(["mirror-compare", str(z), "--strong", t1, "--weak", t2, "--out", str(out)]) == 0
    cmp_ = json.loads(out.read_text())
    assert cmp_["provenance"] == "simulated" and len(cmp_["phase"]) == 50


def test_binary_track_round_trip(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(["reconstruct", "--backend", "synthetic", "--out", str(a), "--duration-s", "4"]) == 0
    assert main(["reconstruct", "--backend", "synthetic", "--out", str(b), "--duration-s", "4", "--track-encoding", "bin",
                 "--zip", str(tmp_path / "b.zip")]) == 0
    assert validate_scene(tmp_path / "b.zip") == []
    ta, tb = read_track(a / "soma_track_77j.json"), read_track(b / "soma_track_77j.json")
    assert np.allclose(ta.joints_global_m, tb.joints_global_m, atol=1e-4)
    assert (b / "soma_track_77j.bin").stat().st_size == 4 * sum(arr.size for arr in tb.arrays().values())
    m = json.loads((a / "manifest.json").read_text())
    assert m["provenance"]["lidar"] == "unavailable" and m["provenance"]["imu"] == "unavailable"
    assert m["slope_correction"]["applied"] is False


@pytest.mark.parametrize("mutate,needle", [
    (lambda m: m["provenance"].__setitem__("per_ski_force", "measured"), "per_ski_force"),
    (lambda m: m["provenance"].__setitem__("pose_3d", "estimated"), "pose_3d"),
    (lambda m: m["provenance"].__setitem__("imu", "measured"), "imu"),
    (lambda m: m.__setitem__("schema_version", "outboard_scene/2.0"), "schema_version"),
    (lambda m: m["assets"].__setitem__("turns", "../turns.json"), "inside the bundle"),
    (lambda m: m["assets"].__setitem__("timeline", "/etc/passwd"), "inside the bundle"),
    (lambda m: m["exports"].__setitem__("include_audio", True), "include_audio"),
    (lambda m: m.__setitem__("video_filename", "some/dir/clip.mov"), "video_filename"),
    (lambda m: m["provenance"].__setitem__("lidar", "smelled"), "lidar"),
])
def test_validator_rejects_tampered_manifests(synthetic_scene, tmp_path, mutate, needle):
    d = _copy(synthetic_scene, tmp_path)
    _edit(d / "manifest.json", mutate)
    errors = validate_scene(d)
    assert errors and any(needle in e for e in errors), errors


def test_validator_rejects_bad_tracks_and_timelines(synthetic_scene, tmp_path):
    d = _copy(synthetic_scene, tmp_path)
    _edit(d / "frame_timeline.json", lambda t: t["pts_s"].__setitem__(5, t["pts_s"][4]))
    assert any("strictly increasing" in e for e in validate_scene(d))

    d2 = _copy(synthetic_scene, tmp_path / "x")
    _edit(d2 / "soma_track_77j.json", lambda t: t.__setitem__("joints_global_m", t["joints_global_m"][:-1]))
    assert any("soma track" in e for e in validate_scene(d2))

    d3 = _copy(synthetic_scene, tmp_path / "y")
    _edit(d3 / "soma_track_77j.json", lambda t: t["soma"].__setitem__("identity_model_type", "smplx"))
    assert any("identity_model_type" in e for e in validate_scene(d3))

    d4 = _copy(synthetic_scene, tmp_path / "z")
    _edit(d4 / "soma_track_77j.json", lambda t: t.__setitem__("contact_ik_applied", True))
    assert any("contact/IK" in e for e in validate_scene(d4))

    d5 = _copy(synthetic_scene, tmp_path / "w")
    _edit(d5 / "turns.json", lambda t: t["turns"][0].__setitem__("apex_frame", t["turns"][0]["apex_frame"] + 1))
    assert any("frame_timeline lookup" in e for e in validate_scene(d5))


def test_zip_slip_and_nested_rejected(synthetic_scene, tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.write(synthetic_scene / "manifest.json", "manifest.json")
        zf.writestr("../evil.json", "{}")
    assert any("inside the bundle" in e for e in validate_scene(bad))
    nested = tmp_path / "nested.zip"
    with zipfile.ZipFile(nested, "w") as zf:
        zf.write(synthetic_scene / "manifest.json", "scene/manifest.json")
    assert any("nested" in e for e in validate_scene(nested))


def test_real_imu_input_is_measured_and_on_frame_clock(tmp_path):
    imu = tmp_path / "imu.json"
    t = np.arange(0, 3.0, 0.01)
    imu.write_text(json.dumps({"t_s": (t - 0.5).tolist(), "ax": [0.0] * len(t), "ay": (1 + 0.2 * np.sin(t)).tolist(), "az": [0.0] * len(t)}))
    out = tmp_path / "s"
    assert main(["reconstruct", "--backend", "synthetic", "--duration-s", "2", "--imu", str(imu), "--imu-offset-s", "0.5",
                 "--out", str(out)]) == 0
    j = json.loads((out / "imu_g25.json").read_text())
    tl = FrameTimeline.load(out / "frame_timeline.json")
    assert j["provenance"] == "measured" and len(j["frame_g25"]) == len(tl)
    assert j["frame_g25"][10] == pytest.approx(1 + 0.2 * np.sin(tl.pts_s[10]), abs=1e-3)
    assert json.loads((out / "manifest.json").read_text())["provenance"]["imu"] == "measured"


def _synth(tmp_path: Path, *extra: str, name: str = "s") -> tuple[int, Path]:
    out = tmp_path / name
    rc = main(["reconstruct", "--backend", "synthetic", "--synthetic-terrain", "--duration-s", "2",
               "--out", str(out), *extra])
    return rc, out


def test_no_slope_correction_records_reason(tmp_path):
    rc, out = _synth(tmp_path, "--no-slope-correction")
    assert rc == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["slope_correction"]["applied"] is False
    assert "no-slope-correction" in m["slope_correction"]["skipped_reason"]
    assert any("slope correction skipped" in n for n in m["notes"])
    assert read_track(out / m["assets"]["soma_track"]).slope_pitch_corrected is False


def test_engine_notes_reach_the_manifest(synthetic_scene):
    m = json.loads((synthetic_scene / "manifest.json").read_text())
    assert any("synthetic kinematics" in n for n in m["notes"])
    hdr = json.loads((synthetic_scene / m["assets"]["soma_track"]).read_text())
    assert hdr["occlusion_provenance"] == "simulated"


def test_bad_clip_id_refused(tmp_path):
    with pytest.raises(SystemExit):
        _synth(tmp_path, "--clip-id", "../escape")
    with pytest.raises(SystemExit):
        _synth(tmp_path, "--clip-id", ".hidden")


def test_rerun_drops_stale_files_and_zip_is_manifest_only(tmp_path):
    rc, out = _synth(tmp_path, "--diorama", "--texture-px", "32", "--grid-max", "12", "--no-pxr",
                     "--track-encoding", "bin")
    assert rc == 0
    assert any(out.glob("*.usdz"))
    (out / "stray.txt").write_text("not part of the bundle")
    rc, out = _synth(tmp_path)
    assert rc == 0
    m = json.loads((out / "manifest.json").read_text())
    assert not any(out.glob("*.usdz")) and not any(out.glob("*.bin"))
    z = write_zip(out, tmp_path / "s.zip")
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    assert names[0] == "manifest.json"
    assert "stray.txt" not in names
    assert set(names) == {"manifest.json", *(v for v in m["assets"].values() if v)}


def test_occlusion_claims_checked(synthetic_scene, tmp_path):
    scene = _copy(synthetic_scene, tmp_path)
    m = json.loads((scene / "manifest.json").read_text())
    _edit(scene / m["assets"]["soma_track"], lambda o: o.update(occlusion_provenance="measured"))
    assert any("occlusion_provenance" in e for e in validate_scene(scene))
    scene2 = tmp_path / "copy2"
    shutil.copytree(synthetic_scene, scene2)
    _edit(scene2 / m["assets"]["soma_track"], lambda o: o.update(occlusion_provenance="unavailable"))
    assert any("occlusion is unavailable" in e for e in validate_scene(scene2))


def test_manifest_engine_soma_lock_required(synthetic_scene, tmp_path):
    scene = _copy(synthetic_scene, tmp_path)
    _edit(scene / "manifest.json", lambda o: o["engine"].pop("soma"))
    assert any("manifest engine" in e for e in validate_scene(scene))


def test_clip_id_from_video_name_is_sanitised():
    from turnpro_companion.cli import _CLIP_ID, _clip_id_from_name
    for stem in ("Ski run 1", ".hidden", "a/b", "..", "ok-name_1.2"):
        cid = _clip_id_from_name(stem)
        assert _CLIP_ID.fullmatch(cid), cid
    assert _clip_id_from_name("Ski run 1") == "Ski_run_1"


def test_slope_correction_is_off_by_default_for_gemx(monkeypatch, tmp_path):
    import turnpro_companion.cli as cli_mod
    from turnpro_companion.soma_engine import Reconstruction, synthetic_reconstruction
    from turnpro_companion.provenance import Provenance
    from turnpro_companion.timeline import synthetic_timeline

    def fake_reconstruct(backend, timeline, **_k):
        tl = synthetic_timeline(60, seed=7, clip_id="synthetic")
        s = synthetic_reconstruction(tl)
        return Reconstruction(s.joint_names, s.joints_global_m, s.root_translation_m, s.root_quat_wxyz,
                              np.ones_like(s.occlusion), "gemx", Provenance.ESTIMATED, timeline=tl)

    monkeypatch.setattr(cli_mod, "reconstruct", fake_reconstruct)
    monkeypatch.setattr(cli_mod, "synthetic_timeline", lambda *a, **k: synthetic_timeline(60, seed=7, clip_id="synthetic"))
    # Route through the synthetic branch of the CLI but return a gemx-labelled reconstruction.
    out = tmp_path / "g"
    rc = main(["reconstruct", "--backend", "synthetic", "--synthetic-terrain", "--out", str(out)])
    assert rc == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["slope_correction"]["applied"] is False
    assert "measured slope" in m["slope_correction"]["skipped_reason"]
    out2 = tmp_path / "g2"
    assert main(["reconstruct", "--backend", "synthetic", "--synthetic-terrain", "--slope-correction",
                 "--out", str(out2)]) == 0
    m2 = json.loads((out2 / "manifest.json").read_text())
    assert m2["slope_correction"]["applied"] is True
    assert any("not yet checked" in n for n in m2["notes"])


def test_foreign_bundle_without_engine_extras_validates(synthetic_scene, tmp_path):
    scene = _copy(synthetic_scene, tmp_path)
    m = json.loads((scene / "manifest.json").read_text())
    _edit(scene / "manifest.json", lambda o: (o.__setitem__("engine", {"name": "other-producer"})))
    _edit(scene / m["assets"]["soma_track"], lambda o: (o.pop("occlusion_provenance"), o.pop("soma")))
    assert validate_scene(scene) == []


def test_write_scene_keeps_diorama_already_in_place(synthetic_scene, tmp_path):
    from turnpro_companion.bundle import read_track, write_scene
    scene = _copy(synthetic_scene, tmp_path)
    m = json.loads((scene / "manifest.json").read_text())
    usdz = scene / m["assets"]["terrain_plinth_usdz"]
    before = usdz.read_bytes()
    tl = FrameTimeline.load(scene / m["assets"]["timeline"])
    write_scene(scene, manifest=m, timeline=tl, track=read_track(scene / m["assets"]["soma_track"]),
                imu=json.loads((scene / m["assets"]["imu_g25"]).read_text()),
                turns=json.loads((scene / m["assets"]["turns"]).read_text()),
                slope_profile=json.loads((scene / "slope_profile.json").read_text()), diorama_src=usdz)
    assert usdz.read_bytes() == before
    assert validate_scene(scene) == []
