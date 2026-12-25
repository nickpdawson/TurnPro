import json
import sys

import numpy as np
import pytest

from turnpro_companion.boxes import (Box, BoxesError, BoxTrack, FrameBoxes, LicenseError, OnnxCocoDetector,
                                     assert_detector_allowed, boxes_from_detector, import_apple_vision,
                                     import_capture_bundle, load_boxes, parse_boxes_json, run_vision_bridge)
from turnpro_companion.cli import main
from turnpro_companion.timeline import FrameTimeline

BLOCKED = ["yolox_humanart.onnx", "weights/YOLOX_HumanArt.onnx", "human-art-detector.onnx", "Human_Art.pt",
           "/models/yolox_x_8xb8-300e_humanart.pth"]


@pytest.mark.parametrize("name", BLOCKED)
def test_human_art_detectors_refused(name):
    with pytest.raises(LicenseError):
        assert_detector_allowed(name)


@pytest.mark.parametrize("name", ["yolox_coco_person.onnx", "rtdetr_coco.onnx", None, "VNDetectHumanRectanglesRequest"])
def test_other_detectors_allowed(name):
    assert_detector_allowed(name)


def test_human_art_refused_everywhere(tmp_path):
    with pytest.raises(LicenseError):
        OnnxCocoDetector(tmp_path / "yolox_humanart.onnx")
    with pytest.raises(LicenseError):
        BoxTrack("coco_detector", 100, 100, [], detector="yolox_humanart")
    obj = {"schema_version": "boxes/1.0", "source": "coco_detector", "detector": "yolox_humanart.onnx",
           "image_width": 100, "image_height": 100, "frames": []}
    with pytest.raises(LicenseError):
        parse_boxes_json(obj)
    p = tmp_path / "humanart_boxes.json"
    p.write_text(json.dumps({**obj, "detector": "x"}))
    with pytest.raises(LicenseError):
        load_boxes(p)


def test_cli_reconstruct_refuses_human_art_boxes(tmp_path):
    p = tmp_path / "boxes.json"
    p.write_text(json.dumps({"schema_version": "boxes/1.0", "source": "coco_detector", "detector": "yolox_humanart",
                             "image_width": 10, "image_height": 10, "frames": []}))
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    rc = main(["reconstruct", str(video), "--boxes", str(p), "--out", str(tmp_path / "o"),
               "--gemx-config", str(tmp_path / "c.yaml"), "--soma-assets", str(tmp_path)])
    assert rc == 2   # refused on the license check, before ffprobe ever runs


def test_cli_reconstruct_refuses_human_art_boxes_file_name(tmp_path):
    p = tmp_path / "yolox_humanart_boxes.json"
    p.write_text(json.dumps({"schema_version": "boxes/1.0", "source": "manual", "image_width": 10,
                             "image_height": 10, "frames": []}))
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    rc = main(["reconstruct", str(video), "--boxes", str(p), "--out", str(tmp_path / "o"),
               "--gemx-config", str(tmp_path / "c.yaml"), "--soma-assets", str(tmp_path)])
    assert rc == 2


def test_apple_vision_import_flips_origin():
    obj = {"image_width": 1000, "image_height": 500, "origin": "bottom_left",
           "observations": [{"frame_index": 0, "boundingBox": [0.1, 0.2, 0.3, 0.4], "confidence": 0.9}]}
    tr = import_apple_vision(obj)
    b = tr.frames[0].boxes[0]
    assert (b.x1, b.y1, b.x2, b.y2) == pytest.approx((100, 200, 400, 400))
    assert tr.source == "apple_vision"


def test_capture_bundle_import_maps_pts_through_timeline():
    tl = FrameTimeline.from_pts([0.0, 0.04, 0.07, 0.11])
    obj = {"schema_version": 6, "person_boxes": {"image_width": 100, "image_height": 100, "origin": "top_left",
           "samples": [{"pts_s": 0.08, "box": [0.1, 0.1, 0.2, 0.5]}]}}
    tr = import_capture_bundle(obj, tl)
    assert tr.frames[0].frame_index == 2
    assert tr.frames[0].boxes[0].y1 == pytest.approx(10)
    with pytest.raises(BoxesError):
        import_capture_bundle({"schema_version": 6})


def test_box_validation_and_best():
    with pytest.raises(BoxesError):
        Box(10, 10, 5, 20)
    with pytest.raises(BoxesError):
        Box(0, 0, 1, 1, score=1.5)
    fb = FrameBoxes(0, 0.0, [Box(0, 0, 10, 10, 0.5), Box(0, 0, 50, 50, 0.9), Box(0, 0, 5, 5, 0.9)])
    assert fb.best().x2 == 50
    with pytest.raises(BoxesError):
        BoxTrack("manual", 100, 100, [FrameBoxes(0, None, [Box(0, 0, 500, 10)])])


def test_round_trip_and_best_per_frame(tmp_path):
    tr = BoxTrack("manual", 200, 100, [FrameBoxes(1, 0.03, [Box(1, 2, 3, 4, 0.7)])])
    p = tmp_path / "b.json"
    tr.save(p)
    back = load_boxes(p)
    arr = back.best_per_frame(3)
    assert np.isnan(arr[0]).all() and arr[1].tolist() == [1, 2, 3, 4, 0.7]
    assert back.coverage(3) == pytest.approx(1 / 3)


def test_vision_bridge_hook(tmp_path):
    script = tmp_path / "bridge.py"
    script.write_text("import json,sys\nprint(json.dumps({'image_width':10,'image_height':10,'observations':"
                      "[{'frame_index':0,'boundingBox':[0,0,0.5,0.5]}]}))\n")
    tr = run_vision_bridge(tmp_path / "clip.mov", f"{sys.executable} {script}")
    assert tr.source == "vision_bridge" and tr.frames[0].boxes[0].x2 == pytest.approx(5)
    with pytest.raises(BoxesError):
        run_vision_bridge(tmp_path / "clip.mov", f"{sys.executable} -c 'import sys; sys.exit(3)'")


class _FakeCoco:
    name = "apache2_coco_person"

    def detect(self, frame):
        return [Box(1, 1, 4, 4, 0.8)]


def test_detector_protocol():
    tl = FrameTimeline.from_pts([0.0, 0.1])
    tr = boxes_from_detector(_FakeCoco(), [np.zeros((8, 8, 3), np.uint8)] * 2, tl, (8, 8))
    assert tr.source == "coco_detector" and tr.coverage(2) == 1.0

    class Bad(_FakeCoco):
        name = "yolox_humanart"
    with pytest.raises(LicenseError):
        boxes_from_detector(Bad(), [], tl, (8, 8))
