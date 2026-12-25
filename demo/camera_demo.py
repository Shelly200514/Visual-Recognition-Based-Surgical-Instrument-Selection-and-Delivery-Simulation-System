"""Interactive *single-frame* MuJoCo RGB-D perception demo; no robot control."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.metrics import SCANS
from evaluation.run import draw, read_index

WIDTH, HEIGHT = 960, 720
METHODS = ("A", "B", "C")
DATA_NAME = "prepared_centered_20261223"
RAW = ROOT / "Capture" / "Image" / "dataset_20261223"
SCENE = ROOT / "models" / "Train scene" / "instruments_dataset.xml"
RUNS = ROOT / "training" / "runs"
JOBS = (
    ("exp_yolo9", "weights/best.pt", "task", "yolo9"),
    ("exp_yolo3", "weights/best.pt", "task", "yolo3"),
    ("exp_resnet18", "best.pt", "model", "resnet18"),
    ("exp_deit_tiny", "best.pt", "model", "deit_tiny"),
)
CONF = .25
HIDDEN = (1.7, 0., 0.)
TITLE = "ScrubRelay / single-frame RGB-D perception (not robot control)"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def formal_weights(runs=RUNS):
    """Fail closed: never load partial/smoke weights or start during formal training."""
    status_file = runs / "pipeline_status.json"
    if not status_file.is_file():
        raise RuntimeError("Formal pipeline status is missing. Finish all four stages first.")
    status = load_json(status_file)
    if status.get("phase") != "formal" or status.get("state") != "complete":
        raise RuntimeError("Formal pipeline has not completed. Do not start camera demo yet.")
    args = status.get("args", {})
    if args.get("dataset") != DATA_NAME or args.get("only") != "all" or args.get("tag") != "":
        raise RuntimeError("This demo requires the original untagged, four-stage formal run.")
    if args.get("imgsz") != 960 or args.get("mask_ratio") != 1 or args.get("mosaic") != 0:
        raise RuntimeError("Formal input/mask configuration differs from this demo.")
    weights = []
    for name, best, key, value in JOBS:
        folder = runs / name
        path = folder / best
        marker_file = folder / "scrubrelay_run.json"
        if status.get("stages", {}).get(name, {}).get("state") != "complete":
            raise RuntimeError(f"Stage {name} is not complete.")
        if not path.is_file() or path.stat().st_size <= 0 or not marker_file.is_file():
            raise RuntimeError(f"Missing completed artifacts for {name}.")
        marker = load_json(marker_file)
        if (marker.get("status") != "complete" or marker.get("dataset") != DATA_NAME
                or marker.get(key) != value):
            raise RuntimeError(f"Wrong completion marker for {name}.")
        if key == "task" and (marker.get("imgsz") != 960 or marker.get("mask_ratio") != 1
                              or marker.get("mosaic") != 0):
            raise RuntimeError(f"Formal detector configuration mismatch for {name}.")
        weights.append(path)
    return weights


def camera_calibration(position, quat, fovy, width=WIDTH, height=HEIGHT):
    """MuJoCo optical-axis depth, camera +Y up and -Z forward, pixel-center convention."""
    p = np.asarray(position, dtype=float)
    q = np.asarray(quat, dtype=float)
    if (p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all()
            or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1., atol=1e-6)
            or not 0. < float(fovy) < 180.):
        raise ValueError("Invalid camera calibration.")
    f = height / (2 * math.tan(math.radians(float(fovy)) / 2))
    return {"position_m": p.tolist(), "quat_wxyz": q.tolist(), "fovy_deg": float(fovy),
            "intrinsics": {"fx": f, "fy": f, "cx": (width - 1) / 2, "cy": (height - 1) / 2}}


@dataclass
class Layout:
    """The layout editor is independent of model predictions and never reads GT masks."""
    row: dict
    moved: bool = False
    hidden: bool = False

    @property
    def edit_scan(self):
        return self.row["poses"][0]["scan"] if self.row["poses"] else None

    def body_pose(self, scan):
        p = next((p for p in self.row["poses"] if p["scan"] == scan), None)
        if p is None or (self.hidden and scan == self.edit_scan):
            return np.array(HIDDEN), np.array([1., 0., 0., 0.])
        pos = np.array(p["body_pos_m"], dtype=float)
        if self.moved and scan == self.edit_scan:
            # Toggle a known +/- 40 mm displacement without pushing the body off the tabletop.
            pos[0] += .040 if pos[0] <= .20 else -.040
        return pos, np.asarray(p["body_quat_wxyz"], dtype=float)


def apply_layout(mj, model, data, layout):
    """Recover recorded geometry/camera, with fixed unrecorded appearance parameters."""
    row = layout.row
    scans = [p["scan"] for p in row["poses"]]
    if len(scans) != len(set(scans)) or not set(scans).issubset(SCANS):
        raise ValueError("Invalid layout scan IDs.")
    for scan in SCANS:
        bid = model.body("tool_" + scan).id
        gid = model.geom("instrument_" + scan).id
        model.body_pos[bid], model.body_quat[bid] = layout.body_pose(scan)
        model.geom_rgba[gid, :3] = .65
    cam = model.camera("top").id
    camera = row["camera"]
    model.cam_pos[cam] = camera["position_m"]
    model.cam_quat[cam] = camera["quat_wxyz"]
    model.cam_fovy[cam] = camera["fovy_deg"]
    table = model.geom("table").id
    model.geom_rgba[table, :3] = row["table"]["rgb"]
    model.geom_matid[table] = model.material(row["table"]["material"]).id
    light = row["light"]
    model.light_pos[0] = light["position_m"]
    model.light_dir[0] = -model.light_pos[0] / np.linalg.norm(model.light_pos[0])
    model.light_diffuse[0] = light["diffuse"]
    model.light_ambient[0] = light["ambient"]
    model.light_specular[0] = .10  # not recorded by collect_dataset.py
    mj.mj_forward(model, data)


def current_camera(mj, model, data):
    cam = model.camera("top").id
    quat = np.empty(4, dtype=np.float64)
    mj.mju_mat2Quat(quat, data.cam_xmat[cam].reshape(9))
    return camera_calibration(data.cam_xpos[cam], quat, model.cam_fovy[cam])


def render_aligned_pair(renderer, data):
    """Render color and registered optical-axis depth, without stepping/editing between them."""
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera="top")
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    try:
        renderer.update_scene(data, camera="top")
        depth = renderer.render().copy().astype(np.float32)
    finally:
        renderer.disable_depth_rendering()
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8 or depth.shape != rgb.shape[:2]:
        raise ValueError("Camera RGB/depth dimensions invalid.")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth


@dataclass
class Snapshot:
    image: np.ndarray
    predictions: dict
    points: dict
    timing: dict
    wall_ms: float


def refresh(mj, model, data, renderer, pipes):
    """Fresh image+depth+calibration go to the existing evaluation adapters, not IDs or GT."""
    start = time.perf_counter()
    camera = current_camera(mj, model, data)
    image, depth = render_aligned_pair(renderer, data)
    predictions, points, timing = pipes.process(image, depth, camera, det_conf=CONF)
    for method in METHODS:
        if len(predictions[method]) != len(points[method]):
            raise ValueError(f"Prediction/position length mismatch for {method}")
    return Snapshot(image, predictions, points, timing, (time.perf_counter() - start)*1000)


def choose_target(objects, points, scan):
    """Unique predicted scan with finite 3-D visible centroid; no simulator ID lookup."""
    if len(objects) != len(points):
        raise ValueError("Prediction/position length mismatch")
    if scan not in SCANS:
        raise ValueError("Unknown requested scan.")
    candidates = [i for i, obj in enumerate(objects)
                  if obj.label == SCANS.index(scan) and math.isfinite(obj.det_score)
                  and obj.det_score >= CONF and math.isfinite(obj.score)]
    if not candidates:
        return None, "NOT DETECTED"
    if len(candidates) > 1:
        return None, "AMBIGUOUS: multiple predictions"
    i = candidates[0]
    point = points[i]
    if point is None or np.shape(point) != (3,) or not np.isfinite(point).all():
        return None, "NO VALID DEPTH"
    return i, "SELECTED PREDICTION (highlight only)"


def fmt_point(point):
    if point is None or np.shape(point) != (3,) or not np.isfinite(point).all():
        return "XYZ unavailable"
    return f"({point[0]:+.3f}, {point[1]:+.3f}, {point[2]:+.3f}) m"


def put(canvas, text, xy, color=(225, 231, 235), size=.55):
    cv2.putText(canvas, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def panel(snapshot, layout, method, scan):
    """Two same-frame images with a fresh selection; never modifies scene objects."""
    image = snapshot.image
    objects, points = snapshot.predictions[method], snapshot.points[method]
    selected, status = choose_target(objects, points, scan)
    output = draw(image, objects, method + " predicted masks", CONF)
    if selected is not None:
        mask = objects[selected].mask.astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, (255, 255, 255), 2)
    raw = image.copy()
    put(raw, "LIVE CAMERA RGB", (12, 28), (255, 255, 255), .7)
    body = np.hstack((cv2.resize(raw, (720, 540)), cv2.resize(output, (720, 540))))
    info = np.full((216, 1440, 3), (26, 32, 38), np.uint8)
    put(info, f"Validation layout {layout.row['frame']} [{layout.row['mode']}] - rerendered, not original pixels   |   Method {method} / CPU", (12, 24))
    move = "hidden" if layout.hidden else ("shifted 40mm" if layout.moved else "original")
    put(info, f"Scene edit object (operator only): {layout.edit_scan} / {move}    |    Requested prediction: {scan}", (12, 48))
    msg = f"{status}: {fmt_point(points[selected])}" if selected is not None else status
    put(info, msg, (12, 78), (170, 255, 185) if selected is not None else (100, 186, 255), .74)
    put(info, f"Model pipeline: {snapshot.timing[method]['pipeline_ms']:.1f} ms | All A/B/C + RGB-D refresh: {snapshot.wall_ms:.1f} ms | No FPS claim", (12, 106))
    for j, (p, point) in enumerate(zip(objects[:9], points[:9])):
        row, col = divmod(j, 3)
        put(info, f"{SCANS[p.label]} score={p.score:.2f}  {fmt_point(point)}",
            (12 + col*480, 133 + row*21), (225, 231, 235), .49)
    if len(objects) > 9:
        put(info, f"+{len(objects)-9} more detections; all listed in terminal.", (970, 194), size=.44)
    put(info, "1/2/3 method | [ ] requested scan | n/p layout | m move edit object | h hide/restore | r refresh | q quit", (12, 205), size=.53)
    return np.vstack((body, info))


def print_results(snapshot, layout, method, scan):
    objects, points = snapshot.predictions[method], snapshot.points[method]
    selected, status = choose_target(objects, points, scan)
    print(f"{layout.row['frame']} {method}: target {scan} {status}"
          + (f" {fmt_point(points[selected])}" if selected is not None else ""), flush=True)
    for p, xyz in zip(objects, points):
        print(f"  {SCANS[p.label]} score={p.score:.3f} detector={p.det_score:.3f} {fmt_point(xyz)}", flush=True)


def headless_sequence(mj, model, data, pipes, layout, scan, output):
    """Render five fresh validation-only scenes; write visual evidence without GUI."""
    output.mkdir(parents=True, exist_ok=True)
    report = {"frame": layout.row["frame"], "target": scan, "edit_scan": layout.edit_scan,
              "device": "cpu", "validation_layout_only": True, "stages": {}}
    original = None
    animation = []
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for name, moved, hidden in (("original", False, False), ("moved", True, False),
                                    ("hidden", True, True), ("restored", False, False),
                                    ("refreshed", False, False)):
            layout.moved, layout.hidden = moved, hidden
            apply_layout(mj, model, data, layout)
            snap = refresh(mj, model, data, renderer, pipes)
            if original is None:
                original = snap.image.copy()
            b, c = snap.predictions["B"], snap.predictions["C"]
            shared = len(b) == len(c) and all(np.array_equal(x.mask, y.mask) for x, y in zip(b, c))
            shared = shared and all((x is None and y is None) or
                                    (x is not None and y is not None and np.array_equal(x, y))
                                    for x, y in zip(snap.points["B"], snap.points["C"]))
            changed = not np.array_equal(original, snap.image)
            if not shared or changed != (moved or hidden):
                raise RuntimeError(f"Camera refresh or shared-front-end check failed at {name}")
            stage = {"rgb_changed_from_original": changed, "bc_identical_masks_xyz": shared,
                     "refresh_ms": snap.wall_ms, "methods": {}}
            for method in METHODS:
                objects, points = snap.predictions[method], snap.points[method]
                selected, status = choose_target(objects, points, scan)
                stage["methods"][method] = {
                    "target_status": status,
                    "target_xyz_m": None if selected is None else np.asarray(points[selected]).tolist(),
                    "pipeline_ms": snap.timing[method]["pipeline_ms"],
                    "predictions": [{"scan": SCANS[obj.label], "score": obj.score,
                                     "xyz_m": None if xyz is None else np.asarray(xyz).tolist()}
                                    for obj, xyz in zip(objects, points)]}
                print_results(snap, layout, method, scan)
                if name == "original" or method == "A":
                    view = panel(snap, layout, method, scan)
                    ok, image = cv2.imencode(".png", view)
                    if not ok:
                        raise RuntimeError("Panel encoding failed")
                    (output / f"{name}_{method}.png").write_bytes(image.tobytes())
                    if method == "A" and name != "refreshed":
                        from PIL import Image
                        animation.append(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
            report["stages"][name] = stage
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if animation:
        animation[0].save(output / "selection_refresh.gif", save_all=True,
                          append_images=animation[1:], duration=1800, loop=0)
    print(f"Validation camera evidence saved to {output}", flush=True)


def run(args):
    weights = formal_weights()
    try:
        import mujoco as mj
    except ImportError as exc:
        raise RuntimeError("Install the course's MuJoCo 4.2.0 in training/.venv after training; see demo/CAMERA_DEMO.md.") from exc
    from evaluation.predictors import Pipelines

    _, rows = read_index(RAW, "val")
    index = next((i for i, row in enumerate(rows) if row["frame"] == args.frame), None)
    if index is None:
        raise ValueError("Frame must be an existing six-digit validation ID.")
    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    if model.vis.quality.offsamples != 0:
        raise ValueError("Expected the validated offsamples=0 dataset scene.")
    # No CUDA inference; the only renderer is the simulator's normal OpenGL camera.
    pipes = Pipelines(*weights, device="cpu", imgsz=960, nms_iou=.7, max_det=30)
    layout, method, request = Layout(rows[index]), args.method, SCANS.index(args.target)
    if args.headless is not None:
        headless_sequence(mj, model, data, pipes, layout, args.target, args.headless)
        return
    window = False
    try:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        window = True
        cv2.resizeWindow(TITLE, 1280, 672)
        with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            dirty = True
            view = None
            while True:
                if dirty:
                    # Clear old observations before fresh render/inference. GUI stays static between actions.
                    view = None
                    busy = np.full((756, 1440, 3), (26, 32, 38), np.uint8)
                    put(busy, "Acquiring and inferring fresh RGB-D frame...", (36, 80), size=.9)
                    cv2.imshow(TITLE, busy)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
                    try:
                        apply_layout(mj, model, data, layout)
                        view = refresh(mj, model, data, renderer, pipes)
                    except Exception as exc:
                        print("Refresh failed:", exc, file=sys.stderr, flush=True)
                    dirty = False
                if view is not None:
                    cv2.imshow(TITLE, panel(view, layout, method, SCANS[request]))
                    print_results(view, layout, method, SCANS[request])
                else:
                    error = np.full((756, 1440, 3), (26, 32, 38), np.uint8)
                    put(error, "No current prediction - refresh failed. See terminal.", (36, 80), size=.9)
                    put(error, "r retry | n/p layout | q quit", (36, 120), size=.7)
                    cv2.imshow(TITLE, error)
                while True:
                    key = cv2.waitKey(100)
                    if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        return
                    if key >= 0:
                        key &= 0xFF
                        break
                if key in (ord("q"), 27):
                    break
                if key in (ord("1"), ord("2"), ord("3")):
                    method = METHODS[key - ord("1")]
                elif key == ord("["):
                    request = (request - 1) % len(SCANS)
                elif key == ord("]"):
                    request = (request + 1) % len(SCANS)
                elif key in (ord("n"), ord("p")):
                    index = (index + (1 if key == ord("n") else -1)) % len(rows)
                    layout, dirty = Layout(rows[index]), True
                elif key == ord("m"):
                    layout.moved, dirty = not layout.moved, True
                elif key == ord("h"):
                    layout.hidden, dirty = not layout.hidden, True
                elif key == ord("r"):
                    dirty = True
    finally:
        if window:
            cv2.destroyWindow(TITLE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", default="000000", help="Validation layout ID only")
    parser.add_argument("--target", choices=SCANS, default="058", help="Requested predicted scan")
    parser.add_argument("--method", choices=METHODS, default="A")
    parser.add_argument("--headless", type=Path, metavar="OUTPUT_DIR",
                        help="No window; save five freshly rendered validation stages and selection animation")
    args = parser.parse_args(argv)
    try:
        run(args)
    except Exception as exc:
        print(f"Camera demo stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
