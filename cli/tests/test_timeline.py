import json
import math

import numpy as np
import pytest

from turnpro_companion.timeline import (FrameTimeline, TimelineError, resample_to_frames, synthetic_timeline)


def test_rejects_non_increasing_and_non_finite():
    with pytest.raises(TimelineError):
        FrameTimeline.from_pts([0.0, 0.1, 0.1])
    with pytest.raises(TimelineError):
        FrameTimeline.from_pts([0.0, 0.2, 0.1])
    with pytest.raises(TimelineError):
        FrameTimeline.from_pts([0.0, math.nan])
    with pytest.raises(TimelineError):
        FrameTimeline.from_pts([0.0, math.inf])
    with pytest.raises(TimelineError):
        FrameTimeline.from_pts([])


def test_floor_lookup_on_variable_rate():
    pts = [0.0, 0.03, 0.05, 0.12, 0.13, 0.30]
    tl = FrameTimeline.from_pts(pts)
    assert tl.frame_at(-0.001) is None
    assert tl.frame_at(0.0) == 0
    assert tl.frame_at(0.0299) == 0
    assert tl.frame_at(0.03) == 1
    assert tl.frame_at(0.119) == 2
    assert tl.frame_at(0.125) == 3
    assert tl.frame_at(0.29) == 4
    assert tl.frame_at(10.0) == 5
    # Nominal-fps indexing would land on frame 4 here; the PTS table says 3.
    assert int(round(0.125 * tl.nominal_fps())) == 4
    assert tl.frame_at(0.125) == 3


def test_lookup_is_binary_search():
    tl = synthetic_timeline(200_000, fps=120, jitter=0.3, seed=3)
    import bisect
    calls = {"n": 0}
    real = bisect.bisect_right

    def counting(a, x, *args, **kw):
        calls["n"] += 1
        return real(a, x, *args, **kw)

    import turnpro_companion.timeline as mod
    mod.bisect.bisect_right = counting
    try:
        for t in np.linspace(0, tl.end_s, 50):
            i = tl.frame_at(float(t))
            assert tl.pts_s[i] <= t and (i + 1 == len(tl) or tl.pts_s[i + 1] > t)
    finally:
        mod.bisect.bisect_right = real
    assert calls["n"] == 50


def test_interpolate_and_bracket():
    tl = FrameTimeline.from_pts([0.0, 0.1, 0.4])
    vals = np.array([[0.0], [1.0], [4.0]])
    assert tl.interpolate(0.05, vals)[0] == pytest.approx(0.5)
    assert tl.interpolate(0.25, vals)[0] == pytest.approx(2.5)
    assert tl.interpolate(0.4, vals)[0] == pytest.approx(4.0)
    assert tl.interpolate(0.41, vals) is None
    assert tl.interpolate(-0.01, vals) is None
    with pytest.raises(TimelineError):
        tl.interpolate(0.1, np.zeros((2, 1)))


def test_synthetic_timeline_is_variable_rate_and_deterministic():
    a = synthetic_timeline(300, fps=29.97, seed=1)
    b = synthetic_timeline(300, fps=29.97, seed=1)
    assert a.pts_s == b.pts_s
    d = np.diff(a.pts_s)
    assert d.max() / d.min() > 1.1


def test_json_round_trip_and_frame_count_check():
    tl = synthetic_timeline(10, seed=2, clip_id="c")
    obj = json.loads(json.dumps(tl.to_json()))
    assert FrameTimeline.from_json(obj) == tl
    obj["frame_count"] = 11
    with pytest.raises(TimelineError):
        FrameTimeline.from_json(obj)
    obj["frame_count"] = 10
    obj["schema_version"] = "frame_timeline/2.0"
    with pytest.raises(TimelineError):
        FrameTimeline.from_json(obj)


def test_resample_series_to_frames_uses_pts():
    tl = FrameTimeline.from_pts([0.0, 0.05, 0.2, 0.9])
    t = np.arange(0, 0.5, 0.01)
    out = resample_to_frames(tl, t, t * 10)
    assert out[:3] == pytest.approx([0.0, 0.5, 2.0])
    assert math.isnan(out[3])  # outside the IMU span: NaN, not extrapolated
