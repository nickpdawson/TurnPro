import math

import numpy as np
import pytest

from turnpro_companion.diorama import synthetic_dem_raster
from turnpro_companion.geotiff import Raster, latlon_to_utm, metres_per_degree
from turnpro_companion.physics import (Dem, canonicalize, correct_slope_pitch, horizontal_headings,
                                       mirror_compare, mirror_permutation, mirror_pose, mirror_quaternions_x,
                                       overhead_separation, slope_profile, stance_tilt_deg)
from turnpro_companion.provenance import Provenance
from turnpro_companion.soma_engine import SOMA77_JOINT_NAMES, SyntheticParams, synthetic_reconstruction
from turnpro_companion.timeline import synthetic_timeline
from turnpro_companion.turns import detect_turns

NAMES = list(SOMA77_JOINT_NAMES)
I = {n: i for i, n in enumerate(NAMES)}


def upright_pose(frames=4):
    """Athletic stance square to a level floor: feet at y=0, head up."""
    from turnpro_companion.soma_engine import _rest_pose
    rest = _rest_pose() + np.array([0, 0.92, 0])
    return np.tile(rest, (frames, 1, 1))


# -- slope pitch ------------------------------------------------------------------

@pytest.mark.parametrize("pitch", [0.0, 12.0, 28.0, 34.0, 41.7])
def test_slope_pitch_correction_removes_backseat_tilt(pitch):
    j = upright_pose()
    before = stance_tilt_deg(j, I["LeftFoot"], I["Head"], pitch)
    after = stance_tilt_deg(correct_slope_pitch(j, pitch), I["LeftFoot"], I["Head"], pitch)
    # The flat-floor pose reads as leaning back by about the slope angle...
    assert before == pytest.approx(np.full(4, before[0]))
    assert before[0] == pytest.approx(stance_tilt_deg(j, I["LeftFoot"], I["Head"], 0)[0] - pitch, abs=1e-6)
    # ...and the correction puts it back to its level-floor stance relative to the slope.
    assert after == pytest.approx(stance_tilt_deg(j, I["LeftFoot"], I["Head"], 0.0), abs=1e-6)


def test_slope_pitch_keeps_boots_planted_and_lengths():
    j = upright_pose(1)
    out = correct_slope_pitch(j, 30.0)
    low = np.argmin(j[0, :, 1])
    assert out[0, low] == pytest.approx(j[0, low])
    d0 = np.linalg.norm(j[0] - j[0, low], axis=1)
    d1 = np.linalg.norm(out[0] - out[0, low], axis=1)
    assert d1 == pytest.approx(d0)
    # Head moves downhill (+Z), never uphill.
    assert out[0, I["Head"], 2] > j[0, I["Head"], 2]


def test_slope_pitch_follows_heading_and_ignores_nan():
    j = upright_pose(2)
    heading = np.array([[1.0, 0, 0], [1.0, 0, 0]])
    out = correct_slope_pitch(j, np.array([20.0, np.nan]), heading=heading)
    assert out[0, I["Head"], 0] > j[0, I["Head"], 0]        # tilted toward +X heading
    assert out[0, I["Head"], 2] == pytest.approx(j[0, I["Head"], 2])
    assert out[1] == pytest.approx(j[1])                     # NaN pitch leaves the frame alone


# -- DEM slope ----------------------------------------------------------------------

def plane_dem(pitch_deg=30.0, lat0=47.0, lon0=-121.0, n=200):
    m_lon, m_lat = metres_per_degree(lat0)
    north = (np.arange(n)[::-1] - n / 2) * 1.0
    east = (np.arange(n) - n / 2) * 1.0
    E, N = np.meshgrid(east, north)
    z = 2000 + N * math.tan(math.radians(pitch_deg)) + E * math.tan(math.radians(5.0))
    return Dem(Raster(z, "geographic", 4326, lon0 + east[0] / m_lon, lat0 + north[0] / m_lat, 1 / m_lon, 1 / m_lat))


def test_slope_profile_pitch_and_camber_on_a_plane():
    dem = plane_dem()
    m_lon, m_lat = metres_per_degree(47.0)
    north = np.linspace(20, -20, 11)  # skiing due south, straight down the fall line
    lat, lon = 47.0 + north / m_lat, np.full(11, -121.0)
    prof = slope_profile(dem, np.linspace(0, 4, 11), lat, lon)
    assert prof.provenance == Provenance.ESTIMATED
    assert np.nanmedian(prof.pitch_deg) == pytest.approx(30.0, abs=0.3)
    # Heading south, the ground rises to the east, which is the skier's left: falls away to the right.
    assert np.nanmedian(prof.camber_deg) == pytest.approx(5.0, abs=0.3)


def test_slope_profile_unavailable_without_dem_or_overlap():
    t, lat, lon = np.array([0.0, 1.0]), np.array([10.0, 10.0001]), np.array([10.0, 10.0])
    assert slope_profile(None, t, lat, lon).provenance == Provenance.UNAVAILABLE
    prof = slope_profile(plane_dem(), t, lat, lon)
    assert prof.provenance == Provenance.UNAVAILABLE and np.isnan(prof.pitch_deg).all()


def test_utm_projected_dem_matches_geographic():
    lat0, lon0 = 45.0, -111.0
    e0, n0 = latlon_to_utm(lat0, lon0, 12, True)
    assert e0 == pytest.approx(500000.0, abs=0.01)
    assert n0 == pytest.approx(4982950.4, abs=2.0)
    m_lon, m_lat = metres_per_degree(lat0)
    e1, n1 = latlon_to_utm(lat0 + 100 / m_lat, lon0 + 100 / m_lon, 12, True)
    assert (e1 - e0, n1 - n0) == pytest.approx((100 * 0.9996, 100 * 0.9996), abs=0.3)
    xs = e0 - 100 + np.arange(200)
    ys = n0 + 100 - np.arange(200)
    X, Y = np.meshgrid(xs, ys)
    z = 1000 + (Y - n0) * math.tan(math.radians(25))
    dem = Dem(Raster(z, "projected", 32612, xs[0], ys[0], 1.0, 1.0))
    north = np.linspace(20, -20, 9)
    prof = slope_profile(dem, np.arange(9.0), lat0 + north / m_lat, np.full(9, lon0))
    assert np.nanmedian(prof.pitch_deg) == pytest.approx(25.0, abs=0.5)


# -- mirroring and overhead metrics ---------------------------------------------------

def test_mirror_permutation_pairs_every_side():
    perm = mirror_permutation(NAMES)
    assert np.array_equal(perm[perm], np.arange(77))
    assert NAMES[perm[I["LeftArm"]]] == "RightArm" and NAMES[perm[I["Hips"]]] == "Hips"
    with pytest.raises(ValueError):
        mirror_permutation(["Hips", "LeftArm"])


def test_mirror_pose_reflects_and_swaps():
    j = upright_pose(1)
    j[0, I["LeftHand"]] += [0.2, 0.1, 0.0]  # asymmetric pose: left hand out and up
    m = mirror_pose(j, NAMES, pivot=np.zeros((1, 3)))
    assert m[0, I["RightHand"]] == pytest.approx(j[0, I["LeftHand"]] * [-1, 1, 1])
    assert m[0, I["LeftHand"]] == pytest.approx(j[0, I["RightHand"]] * [-1, 1, 1])
    assert mirror_pose(m, NAMES, pivot=np.zeros((1, 3))) == pytest.approx(j)
    # Mirroring across a heading of +X reflects Z instead.
    mh = mirror_pose(j, NAMES, heading=np.array([[1.0, 0, 0]]), pivot=np.zeros((1, 3)))
    assert mh[0, I["RightHand"]] == pytest.approx(j[0, I["LeftHand"]] * [1, 1, -1])


def test_mirror_quaternion():
    q = np.array([math.cos(0.3), 0, math.sin(0.3), 0])  # yaw left
    assert mirror_quaternions_x(q) == pytest.approx([math.cos(0.3), 0, -math.sin(0.3), 0])


def _yaw(points, idx, angle):
    c, s = math.cos(angle), math.sin(angle)
    r = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    out = points.copy()
    out[:, idx] = points[:, idx] @ r.T
    return out


def test_overhead_separation_signs_and_mirror():
    j = upright_pose(1)
    j -= j[:, I["Hips"]][:, None]
    upper = [i for i, n in enumerate(NAMES) if n not in ("Hips", "Spine1") and not n.endswith(("Leg", "Shin", "Foot", "ToeBase", "ToeEnd"))]
    lower = [i for i in range(77) if i not in upper]
    pose = _yaw(_yaw(j, lower, math.radians(20)), upper, math.radians(-10))
    m = overhead_separation(pose, NAMES)
    assert m.hip_counter_rotation_deg[0] == pytest.approx(20, abs=1e-6)
    assert m.shoulder_rotation_deg[0] == pytest.approx(-10, abs=1e-6)
    assert m.separation_deg[0] == pytest.approx(-30, abs=1e-6)
    mm = overhead_separation(mirror_pose(pose, NAMES, pivot=np.zeros((1, 3))), NAMES)
    assert mm.separation_deg[0] == pytest.approx(30, abs=1e-6)
    assert mm.hip_counter_rotation_deg[0] == pytest.approx(-20, abs=1e-6)
    assert m.provenance == Provenance.ESTIMATED
    assert overhead_separation(pose, NAMES, pose_provenance="simulated").provenance == Provenance.SIMULATED


def test_mirror_compare_symmetric_turns_match():
    tl = synthetic_timeline(240, fps=30, seed=5)
    # Noise-free: 2 mm joint noise is amplified by the hip line's short overhead
    # projection at high inclination, which would hide the geometry under test.
    rec = synthetic_reconstruction(tl, SyntheticParams(noise_m=0.0))
    turns = detect_turns(tl, rec.root_translation_m, rec.pose_provenance)["turns"]
    assert len(turns) >= 2 and turns[0]["direction"] != turns[1]["direction"]
    cmp_ = mirror_compare(tl, rec.joints_global_m, NAMES, 0, turns[0], turns[1], pose_provenance="simulated")
    assert np.nanmean(cmp_.rms_joint_distance_m) < 0.005
    assert cmp_.strong_mirrored_separation_deg == pytest.approx(cmp_.weak_separation_deg, abs=0.5)
    assert cmp_.provenance == Provenance.SIMULATED
    with pytest.raises(ValueError):
        mirror_compare(tl, rec.joints_global_m, NAMES, 0, turns[0], turns[0], pose_provenance="simulated")


def test_synthetic_turns_and_counter_rotation():
    tl = synthetic_timeline(240, fps=30, seed=5)
    # Noise-free: 2 mm joint noise is amplified by the hip line's short overhead
    # projection at high inclination, which would hide the geometry under test.
    rec = synthetic_reconstruction(tl, SyntheticParams(noise_m=0.0))
    heading = horizontal_headings(rec.root_translation_m, tl)
    m = overhead_separation(rec.joints_global_m, NAMES, heading=heading, pose_provenance="simulated")
    canon = canonicalize(rec.joints_global_m, heading, 0)
    assert np.allclose(canon[:, 0], 0)
    # Shoulders stay squarer to the fall line than hips, so separation opposes hip rotation.
    big = np.abs(m.hip_counter_rotation_deg) > 3
    assert np.all(np.sign(m.separation_deg[big]) == np.sign(m.hip_counter_rotation_deg[big]))
    turns = detect_turns(tl, rec.root_translation_m, "simulated")
    assert turns["provenance"] == "simulated"
    for t in turns["turns"]:
        assert t["start_s"] < t["apex_s"] < t["end_s"]
        assert t["apex_frame"] == tl.frame_at(t["apex_s"])
        assert t["end_s"] - t["start_s"] == pytest.approx(1.6, abs=0.12)


def test_synthetic_dem_slope():
    dem = Dem(synthetic_dem_raster(pitch_deg=30.0))
    gx, gy = dem.gradient(47.0, -121.0)
    assert math.degrees(math.atan(gy)) == pytest.approx(30.0, abs=1.0)
