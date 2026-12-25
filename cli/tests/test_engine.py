import numpy as np
import pytest

from turnpro_companion.boxes import Box, BoxTrack, FrameBoxes
from turnpro_companion.provenance import Provenance
from turnpro_companion.boxes import LicenseError
from turnpro_companion.soma_engine import (build_conditions_with_boxes, continuous_quats, gemx_to_reconstruction,
                                           prepare_gemx_config)
from turnpro_companion.soma_engine import (GEMX_RATE_HZ, IDENTITY_DIM, SOMA77_JOINT_NAMES, EngineError,
                                           Reconstruction, SomaConfig, SuppliedBoxesDetector, boxes_on_gemx_clock,
                                           float64_to_float32, lock_identity, plan_devices, select_raw_global,
                                           synthetic_reconstruction, weights_report)
from turnpro_companion.physics import mirror_permutation
from turnpro_companion.timeline import FrameTimeline, synthetic_timeline


def test_soma_config_defaults_are_locked():
    c = SomaConfig()
    assert c.identity_model_type == "soma"
    assert len(c.identity_coeffs) == IDENTITY_DIM and all(v == 0 for v in c.identity_coeffs)
    assert c.contact_ik_disabled is True
    assert c.prediction_key == "raw_predictions.pred_soma_params_global"
    j = c.to_json()
    assert j["identity_coeffs_zeroed"] is True and j["mesh_exported"] is False
    assert "outerwear_loft" not in j and "tucked_boot_feet" not in j   # render hints only, never claimed as applied


@pytest.mark.parametrize("kwargs", [
    {"identity_model_type": "smplx"}, {"identity_model_type": "mano"}, {"identity_model_type": "mhr"},
    {"identity_coeffs": (0.1,) + (0.0,) * (IDENTITY_DIM - 1)}, {"identity_coeffs": (0.0,) * 10},
    {"contact_ik_disabled": False}, {"soma_version": "0.3.2"}, {"prediction_key": "pred_soma_params_global"},
])
def test_soma_config_refuses_unsafe_settings(kwargs):
    with pytest.raises(EngineError):
        SomaConfig(**kwargs)


def test_lock_identity_zeroes_coeffs():
    params = {"identity_coeffs": np.ones((1, 5, IDENTITY_DIM)), "body_pose": np.ones((1, 5, 3))}
    out = lock_identity(params)
    assert np.all(out["identity_coeffs"] == 0) and out["identity_coeffs"].shape == (1, 5, IDENTITY_DIM)
    assert np.all(params["identity_coeffs"] == 1)  # input untouched
    assert np.all(out["body_pose"] == 1)


def test_select_raw_global_never_returns_contact_ik():
    raw = {"body_pose": "raw"}
    ik = {"body_pose": "ik"}
    post = {"postprocessing": True, "pred_soma_params_global": ik, "raw_predictions": {"pred_soma_params_global": raw}}
    assert select_raw_global(post) is raw
    assert select_raw_global({"pred_soma_params_global": raw, "coordinates": {"global": "raw_world_rollout_meters"}}) is raw
    with pytest.raises(EngineError):
        select_raw_global({"postprocessing": True, "pred_soma_params_global": ik})
    with pytest.raises(EngineError):
        select_raw_global({"pred_soma_params_global": ik, "coordinates": {"global": "world_meters_after_contact_ik"}})


def test_float64_cast_for_metal():
    tree = {"a": np.ones(3, np.float64), "b": [np.zeros(2, np.int64)], "c": 1.0}
    out = float64_to_float32(tree)
    assert out["a"].dtype == np.float32 and out["b"][0].dtype == np.int64
    with pytest.raises(EngineError):
        float64_to_float32(np.array([1e300]))
    assert np.isinf(float64_to_float32(np.array([np.inf]))[0])


def test_device_plan_without_torch_is_cpu():
    plan = plan_devices("cpu")
    assert (plan.features, plan.motion, plan.soma) == ("cpu", "cpu", "cpu")
    with pytest.raises(EngineError):
        plan_devices("tpu")


def test_soma77_layout():
    assert len(SOMA77_JOINT_NAMES) == 77 and SOMA77_JOINT_NAMES[0] == "Hips"
    assert len(set(SOMA77_JOINT_NAMES)) == 77
    perm = mirror_permutation(SOMA77_JOINT_NAMES)
    assert SOMA77_JOINT_NAMES[perm[SOMA77_JOINT_NAMES.index("LeftHandPinkyEnd")]] == "RightHandPinkyEnd"


def test_synthetic_backend_is_deterministic_and_simulated():
    tl = synthetic_timeline(90, seed=4)
    a, b = synthetic_reconstruction(tl), synthetic_reconstruction(tl)
    assert np.array_equal(a.joints_global_m, b.joints_global_m)
    assert a.pose_provenance == Provenance.SIMULATED and a.backend == "synthetic"
    assert a.joints_global_m.shape == (90, 77, 3)
    assert np.allclose(np.linalg.norm(a.root_quat_wxyz, axis=1), 1)
    with pytest.raises(EngineError):
        Reconstruction(a.joint_names, a.joints_global_m, a.root_translation_m, a.root_quat_wxyz, a.occlusion,
                       "synthetic", Provenance.ESTIMATED)


def test_boxes_resampled_to_gemx_clock():
    tl = FrameTimeline.from_pts([0.0, 0.05, 0.1])
    tr = BoxTrack("manual", 100, 100, [FrameBoxes(0, 0.0, [Box(0, 0, 10, 10, 1.0)]),
                                      FrameBoxes(1, 0.05, [Box(10, 0, 20, 10, 1.0)]),
                                      FrameBoxes(2, 0.1, [Box(20, 0, 30, 10, 1.0)])])
    b, s = boxes_on_gemx_clock(tr, tl, 0.0, 5)
    assert b[1, 0] == pytest.approx(20 * (1 / GEMX_RATE_HZ) / 0.1)   # interpolated by PTS, not index
    assert b[3] == pytest.approx([20, 0, 30, 10])                      # k=3 is t=0.1 s, the last frame
    assert np.isnan(b[4]).all()                                          # past the clip: a gap, not a guess
    det = SuppliedBoxesDetector(b)
    boxes0, scores0 = det.detect(None)
    assert boxes0.shape == (1, 4)
    assert scores0.tolist() == [1.0]   # replayed above ByteTracker's 0.5 start gate
    for _ in range(3):
        det.detect(None)
    empty, _ = det.detect(None)
    assert empty.shape == (0, 4)


def test_weights_report_flags_forbidden(tmp_path):
    (tmp_path / "vitpose.pth").write_bytes(b"x")
    (tmp_path / "yolox_humanart.onnx").write_bytes(b"x")
    (tmp_path / "SMPLX_NEUTRAL.npz").write_bytes(b"x")
    rep = weights_report(tmp_path)
    assert "vitpose.pth" in rep["found"]["nvidia/GEM-X"]
    assert sorted(rep["forbidden"]) == ["SMPLX_NEUTRAL.npz", "yolox_humanart.onnx"]


class _FakeBodyVideo:
    """Stands in for gem.inference.body_video: builds YOLOXONNX from module scope."""

    def __init__(self, checkpoint="weights/yolox_humanart.onnx", raise_inside=False):
        self.checkpoint = checkpoint
        self.raise_inside = raise_inside
        self.detections = []

        class Stock:
            def __init__(self, *_a, **_k):
                raise AssertionError("stock detector must never be built")
        self.YOLOXONNX = Stock
        self.stock = Stock

    def build_body_conditions(self, frames, cfg, device="cpu"):
        det = self.YOLOXONNX(cfg["detector"]["checkpoint"], device=device)
        for f in frames:
            self.detections.append(det.detect(f))
        if self.raise_inside:
            raise RuntimeError("boom")
        return "sequence", "tracks", "camera"


def test_prepare_gemx_config_drops_stock_detector():
    cfg = prepare_gemx_config({"detector": {"checkpoint": "weights/yolox_humanart.onnx"}, "motion": {}})
    assert "humanart" not in cfg["detector"]["checkpoint"]


def test_build_conditions_replays_boxes_and_restores_class():
    bv = _FakeBodyVideo()
    b = np.array([[0, 0, 5, 5], [np.nan] * 4, [1, 1, 6, 6]], float)
    cfg = prepare_gemx_config({"detector": {"checkpoint": bv.checkpoint}})
    out = build_conditions_with_boxes(bv, [None] * 3, cfg, SuppliedBoxesDetector(b), "cpu")
    assert out == ("sequence", "tracks", "camera")
    assert [d[0].shape[0] for d in bv.detections] == [1, 0, 1]
    assert bv.YOLOXONNX is bv.stock


def test_build_conditions_restores_class_on_error_and_refuses_human_art():
    bv = _FakeBodyVideo(raise_inside=True)
    cfg = prepare_gemx_config({"detector": {}})
    with pytest.raises(RuntimeError):
        build_conditions_with_boxes(bv, [None], cfg, SuppliedBoxesDetector(np.zeros((1, 4))), "cpu")
    assert bv.YOLOXONNX is bv.stock
    bv2 = _FakeBodyVideo()
    with pytest.raises(LicenseError):
        build_conditions_with_boxes(bv2, [None], {"detector": {"checkpoint": "yolox_humanart.onnx"}},
                                    SuppliedBoxesDetector(np.zeros((1, 4))), "cpu")
    assert bv2.YOLOXONNX is bv2.stock


def test_continuous_quats_removes_sign_flips():
    q = np.array([[1, 0, 0, 0], [-0.999, -0.0447, 0, 0], [0.99, 0.141, 0, 0]], float)
    c = continuous_quats(q)
    assert all(np.dot(c[i], c[i - 1]) > 0 for i in range(1, len(c)))
    assert np.allclose(np.abs(c), np.abs(q))


def test_gemx_to_reconstruction_trims_to_analysed_span():
    tl = synthetic_timeline(120, fps=30.0, seed=1, clip_id="c")   # about 4 s
    n = 61                                                         # GEM-X saw 1.0 s .. 3.0 s
    joints = np.zeros((n, len(SOMA77_JOINT_NAMES), 3))
    joints[:, :, 0] = np.arange(n)[:, None]
    orient = np.zeros((n, 3))
    orient[:, 1] = np.linspace(-1.5, -2.8, n)                      # -Y sweep: raw quaternions flip sign
    from turnpro_companion.soma_engine import axis_angle_to_matrix, matrix_to_quat_wxyz
    raw = np.stack([matrix_to_quat_wxyz(axis_angle_to_matrix(v)) for v in orient])
    assert min(np.dot(raw[i], raw[i - 1]) for i in range(1, n)) < 0   # the input really does flip
    r = gemx_to_reconstruction(joints, orient, SOMA77_JOINT_NAMES, tl, 1.0)
    pts = np.asarray(r.timeline.pts_s)
    assert pts[0] >= 1.0 - 1e-9 and pts[-1] <= 1.0 + (n - 1) / GEMX_RATE_HZ + 1e-9
    assert len(r.timeline) < len(tl)
    assert r.joints_global_m.shape[0] == len(r.timeline)
    assert r.occlusion_provenance == Provenance.UNAVAILABLE
    assert r.pose_provenance == Provenance.ESTIMATED
    assert any("trimmed" in note and "source frame" in note for note in r.notes)
    assert np.allclose(np.linalg.norm(r.root_quat_wxyz, axis=1), 1.0)
    assert all(np.dot(r.root_quat_wxyz[i], r.root_quat_wxyz[i - 1]) > 0.99 for i in range(1, len(pts)))


def test_gemx_to_reconstruction_rejects_disjoint_span():
    tl = FrameTimeline.from_pts([0.0, 0.1, 0.2])
    with pytest.raises(EngineError):
        gemx_to_reconstruction(np.zeros((3, 77, 3)), np.zeros((3, 3)), SOMA77_JOINT_NAMES, tl, 5.0)
