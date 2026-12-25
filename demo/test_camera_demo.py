"""Mock-only camera demo checks; no trained weights, real renderer, or GPU required."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from demo import camera_demo as demo
from evaluation.metrics import Instance, visible_centroid


class FakeRenderer:
    def __init__(self, *, fail_depth=False):
        self.depth_mode = False
        self.calls = []
        self.fail_depth = fail_depth

    def disable_depth_rendering(self):
        self.depth_mode = False
        self.calls.append("rgb mode")

    def enable_depth_rendering(self):
        self.depth_mode = True
        self.calls.append("depth mode")

    def update_scene(self, data, *, camera):
        self.calls.append((data, camera))

    def render(self):
        self.calls.append("render depth" if self.depth_mode else "render RGB")
        if self.depth_mode:
            if self.fail_depth:
                raise RuntimeError("fake depth error")
            return np.full((demo.HEIGHT, demo.WIDTH), .5, np.float32)
        return np.full((demo.HEIGHT, demo.WIDTH, 3), [12, 34, 56], np.uint8)


class FakePath:
    """Tiny in-memory Path substitute: guard is exercised without creating files."""
    def __init__(self, files, key=""):
        self.files, self.key = files, key

    def __truediv__(self, name):
        return FakePath(self.files, (self.key + "/" + name).lstrip("/"))

    def __str__(self):
        return self.key

    def is_file(self):
        return self.key in self.files

    def stat(self):
        return SimpleNamespace(st_size=len(self.files[self.key]))

    def read_text(self, **kw):
        return self.files[self.key]


def done_files():
    status = {"phase": "formal", "state": "complete", "args": {
        "dataset": demo.DATA_NAME, "only": "all", "tag": "",
        "mask_ratio": 1, "imgsz": 960, "mosaic": 0.},
        "stages": {n: {"state": "complete"} for n, *_ in demo.JOBS}}
    files = {"pipeline_status.json": json.dumps(status)}
    for name, best, key, value in demo.JOBS:
        files[f"{name}/{best}"] = "fake local weight bytes"
        marker = {"status": "complete", "dataset": demo.DATA_NAME, key: value}
        if key == "task":
            marker.update(imgsz=960, mask_ratio=1, mosaic=0.)
        files[f"{name}/scrubrelay_run.json"] = json.dumps(marker)
    return files, status


class CameraDemoTest(unittest.TestCase):
    def test_weight_guard_requires_all_formal_stages(self):
        files, status = done_files()
        self.assertEqual([str(x) for x in demo.formal_weights(FakePath(files))],
                         [name + "/" + best for name, best, *_ in demo.JOBS])
        status["state"] = "running"
        files["pipeline_status.json"] = json.dumps(status)
        with self.assertRaisesRegex(RuntimeError, "not completed"):
            demo.formal_weights(FakePath(files))
        status["state"] = "complete"
        status["stages"]["exp_deit_tiny"]["state"] = "running"
        files["pipeline_status.json"] = json.dumps(status)
        with self.assertRaisesRegex(RuntimeError, "not complete"):
            demo.formal_weights(FakePath(files))

    def test_wrong_smoke_marker_refused(self):
        files, _ = done_files()
        marker = "exp_yolo9/scrubrelay_run.json"
        vals = json.loads(files[marker])
        vals["dataset"] = "export_smoke_20261223"
        files[marker] = json.dumps(vals)
        with self.assertRaisesRegex(RuntimeError, "Wrong completion marker"):
            demo.formal_weights(FakePath(files))

    def test_layout_edit_does_not_mutate_validation_record(self):
        row = {"poses": [{"scan": "058", "body_pos_m": [.18, .02, .018],
                          "body_quat_wxyz": [1., 0., 0., 0.]},
                         {"scan": "079", "body_pos_m": [-.1, .15, 0.],
                          "body_quat_wxyz": [1., 0., 0., 0.]}]}
        layout = demo.Layout(row)
        a = layout.body_pose("058")[0]
        layout.moved = True
        np.testing.assert_allclose(layout.body_pose("058")[0] - a, [.04, 0., 0.])
        np.testing.assert_allclose(layout.body_pose("079")[0], [-.1, .15, 0.])
        layout.hidden = True
        np.testing.assert_allclose(layout.body_pose("058")[0], demo.HIDDEN)
        np.testing.assert_allclose(layout.body_pose("054")[0], demo.HIDDEN)
        layout.hidden = False
        layout.moved = False
        np.testing.assert_allclose(layout.body_pose("058")[0], a)
        self.assertEqual(row["poses"][0]["body_pos_m"], [.18, .02, .018])

    def test_calibration_pixel_centres_and_world_axis(self):
        camera = demo.camera_calibration([0., 0., 1.], [1., 0., 0., 0.], 90, 6, 4)
        self.assertAlmostEqual(camera["intrinsics"]["fx"], 2.)
        self.assertEqual(camera["intrinsics"]["cx"], 2.5)
        self.assertEqual(camera["intrinsics"]["cy"], 1.5)
        mask = np.zeros((4, 6), bool)
        mask[0:2, 3:5] = True
        xyz = visible_centroid(mask, np.full(mask.shape, .5), camera)
        np.testing.assert_allclose(xyz, [.25, .25, .5])
        with self.assertRaisesRegex(ValueError, "Invalid camera"):
            demo.camera_calibration([0., 0., 1.], [0., 0., 0., 0.], 45.)

    def test_aligned_pair_same_top_camera_and_fresh_rgb_to_bgr(self):
        renderer, data = FakeRenderer(), object()
        bgr, depth = demo.render_aligned_pair(renderer, data)
        self.assertEqual(renderer.calls, ["rgb mode", (data, "top"), "render RGB",
                                         "depth mode", (data, "top"), "render depth", "rgb mode"])
        self.assertFalse(renderer.depth_mode)
        np.testing.assert_equal(bgr[20, 10], [56, 34, 12])
        self.assertEqual(depth.dtype, np.float32)
        self.assertEqual(float(depth[20, 10]), .5)
        broken = FakeRenderer(fail_depth=True)
        with self.assertRaisesRegex(RuntimeError, "fake depth error"):
            demo.render_aligned_pair(broken, data)
        self.assertFalse(broken.depth_mode)

    def test_refresh_only_receives_rgb_depth_and_current_camera(self):
        from unittest.mock import Mock
        methods = {m: [] for m in demo.METHODS}
        timing = {m: {"pipeline_ms": 1.} for m in demo.METHODS}
        pipes = Mock()
        pipes.process.return_value = (methods, methods.copy(), timing)
        cal = demo.camera_calibration([.1, .2, .7], [1, 0, 0, 0], 45.)
        with patch.object(demo, "current_camera", return_value=cal):
            s = demo.refresh(None, None, object(), FakeRenderer(), pipes)
        (image, depth, camera), kw = pipes.process.call_args
        self.assertIs(image, s.image)
        self.assertEqual(camera, cal)
        self.assertEqual(depth.shape, (720, 960))
        self.assertEqual(kw, {"det_conf": demo.CONF})
        self.assertEqual(s.predictions, methods)
        self.assertGreaterEqual(s.wall_ms, 0.)

    def test_selection_uses_only_current_prediction_and_never_stale_target(self):
        mask = np.ones((2, 2), bool)
        p = Instance(demo.SCANS.index("058"), mask, .6, .8)
        other = Instance(demo.SCANS.index("063"), mask, .7, .8)
        xyz = [.1, .02, .02]
        self.assertEqual(demo.choose_target([other, p], [xyz, xyz], "058")[0], 1)
        self.assertEqual(demo.choose_target([], [], "058"), (None, "NOT DETECTED"))
        self.assertEqual(demo.choose_target([p], [None], "058"), (None, "NO VALID DEPTH"))
        self.assertEqual(demo.choose_target([p, p], [xyz, xyz], "058")[0], None)
        low = Instance(p.label, mask, .2, .2)
        self.assertEqual(demo.choose_target([low], [xyz], "058")[0], None)

    def test_panel_builds_only_current_result(self):
        p = Instance(demo.SCANS.index("058"), np.zeros((720, 960), bool), .6, .8)
        p.mask[48:60, 52:75] = True
        im = np.zeros((720, 960, 3), np.uint8)
        s = demo.Snapshot(im, {"A": [p]}, {"A": [[.1, 0, .02]]},
                          {"A": {"pipeline_ms": 15.}}, 39.)
        layout = demo.Layout({"frame": "000000", "mode": "dense", "poses": [{"scan": "058"}]})
        panel = demo.panel(s, layout, "A", "058")
        self.assertEqual(panel.shape, (756, 1440, 3))
        self.assertFalse(s.image.any())   # overlay must not mutate raw RGB pixels


if __name__ == "__main__":
    unittest.main()
