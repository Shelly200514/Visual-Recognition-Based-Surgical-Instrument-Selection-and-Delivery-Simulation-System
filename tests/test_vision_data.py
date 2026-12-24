"""Read-only contract tests for the formal ScrubRelay vision dataset.

Run from the project root:
    python -m unittest discover -s tests -p test_vision_data.py -v

Generated data are intentionally not committed. The integration cases skip when
the local raw / prepared dataset has not yet been generated.
"""
from pathlib import Path
import collections
import csv
import hashlib
import itertools
import json
import math
import os
import random
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Capture" / "Image" / os.getenv("SCRUBRELAY_DATASET_NAME", "dataset_20261223")
PREPARED = ROOT / "training" / "datasets" / os.getenv("SCRUBRELAY_PREPARED_NAME", "prepared_20261223")
SCANS = ("054", "058", "062", "063", "071", "079", "093", "095", "098")
SPLITS = ("train", "val", "test")
MODES = ("single", "multi", "dense", "complex")
MODE_COUNTS = {"single": (1, 1), "multi": (2, 3), "dense": (4, 6), "complex": (7, 9)}


def read_image(path, flag):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flag)
    if image is None:
        raise ValueError(f"Image cannot be decoded: {path.name}")
    return image


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def scene_fingerprint(record):
    # Exact layout comparison only; this is not a near-duplicate image detector.
    parts = [record["camera"], record["table"], record["light"],
             sorted(record["poses"], key=lambda pose: pose["scan"])]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def expected_square_crop(image, binary, padding=.15):
    ys, xs = np.where(binary)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    side = max(2, math.ceil(max(x1 - x0, y1 - y0) * (1 + 2 * padding)))
    left, top = math.floor((x0 + x1 - side) / 2), math.floor((y0 + y1 - side) / 2)
    right, bottom = left + side, top + side
    height, width = image.shape[:2]
    sl, st, sr, sb = max(left, 0), max(top, 0), min(right, width), min(bottom, height)
    result = np.full((side, side, 3), 114, dtype=np.uint8)
    result[st - top:sb - top, sl - left:sr - left] = image[st:sb, sl:sr]
    return result


def polygon_iou(coords, mask):
    height, width = mask.shape
    points = np.rint(coords * [width, height]).astype(np.int32)
    restored = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(restored, [points], 1)
    predicted = restored.astype(bool)
    return np.count_nonzero(predicted & mask) / np.count_nonzero(predicted | mask)


class VisionDatasetContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (RAW / "dataset_config.json").exists() or not (PREPARED / "export_summary.json").exists():
            raise unittest.SkipTest("Generate formal raw and prepared data locally first")
        cls.config = json.loads((RAW / "dataset_config.json").read_text(encoding="utf-8"))
        cls.width, cls.height = cls.config["width"], cls.config["height"]
        cls.raw_summary = json.loads((RAW / "summary.json").read_text(encoding="utf-8"))
        cls.export_summary = json.loads((PREPARED / "export_summary.json").read_text(encoding="utf-8"))
        cls.frames = {split: read_lines(RAW / split / "frames.jsonl") for split in SPLITS}
        with (PREPARED / "polygon_audit.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        cls.audit = {(r["split"], r["frame"], r["scan_id"]): float(r["iou"]) for r in rows}
        if len(cls.audit) != len(rows):
            raise ValueError("Duplicate polygon-audit instance keys")

    def test_config_and_scene_hash(self):
        self.assertEqual((self.width, self.height), (960, 720))
        self.assertEqual(self.config["background_mask_value"], 0)
        self.assertEqual(self.config["depth"], "camera optical-axis meters, float32 npy")
        self.assertEqual(self.config["classes"], [
            {"fine_id": i, "coarse_id": i // 3, "scan": scan, "mask_value": i + 1}
            for i, scan in enumerate(SCANS)
        ])
        scene = ROOT / "models" / "Train scene" / self.config["scene_file"]
        self.assertEqual(hashlib.sha256(scene.read_bytes()).hexdigest(), self.config["scene_sha256"])

    def test_split_metadata_counts_and_apparent_layout_uniqueness(self):
        fingerprints = set()
        expected_modes = self.config["split_plan"]
        total_instances = 0
        all_pairs = set()
        for split in SPLITS:
            counts = collections.Counter()
            modes = collections.Counter()
            overlap_requests = collections.Counter()
            ids = set()
            for frame in self.frames[split]:
                with self.subTest(split=split, frame=frame["frame"]):
                    stem = frame["frame"]
                    self.assertNotIn(stem, ids)
                    ids.add(stem)
                    active = set(frame["visible_pixels"])
                    self.assertEqual(active, {p["scan"] for p in frame["poses"]})
                    self.assertEqual(len(active), len(frame["poses"]))
                    self.assertTrue(active <= set(SCANS))
                    mode = frame["mode"]
                    lo, hi = MODE_COUNTS[mode]
                    self.assertTrue(lo <= len(active) <= hi)
                    self.assertTrue(all(n >= 70 for n in frame["visible_pixels"].values()))
                    for p in frame["poses"]:
                        self.assertEqual(p["fine_class"], SCANS.index(p["scan"]))
                        self.assertEqual(p["coarse_class"], p["fine_class"] // 3)
                    cam = frame["camera"]
                    self.assertAlmostEqual(float(np.linalg.norm(cam["quat_wxyz"])), 1.0, places=8)
                    focal = self.height / (2 * math.tan(math.radians(cam["fovy_deg"]) / 2))
                    intr = cam["intrinsics"]
                    self.assertAlmostEqual(intr["fx"], focal, places=6)
                    self.assertAlmostEqual(intr["fy"], focal, places=6)
                    self.assertEqual((intr["cx"], intr["cy"]), ((self.width - 1) / 2, (self.height - 1) / 2))
                    fingerprint = scene_fingerprint(frame)
                    self.assertNotIn(fingerprint, fingerprints)
                    fingerprints.add(fingerprint)
                    if frame["overlap_requested"]:
                        overlap_requests[mode] += 1
                    counts.update(active)
                    modes[mode] += 1
                    all_pairs.update(itertools.combinations(sorted(active), 2))
            with self.subTest(split=split):
                self.assertEqual([modes[m] for m in MODES], expected_modes[split])
                self.assertEqual(dict(counts), self.raw_summary[split]["instances_by_scan"])
                self.assertEqual(dict(overlap_requests), self.raw_summary[split]["overlap_requested"])
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
                self.assertEqual(sum(counts.values()), self.export_summary[split]["instances"])
                for task in ("yolo9", "yolo3"):
                    self.assertEqual({p.stem for p in (PREPARED / task / "images" / split).glob("*.png")}, ids)
                    self.assertEqual({p.stem for p in (PREPARED / task / "labels" / split).glob("*.txt")}, ids)
                for kind, suffix in (("rgb", "*.png"), ("mask", "*.png"), ("depth", "*.npy")):
                    self.assertEqual({p.stem for p in (RAW / split / kind).glob(suffix)}, ids)
                for scan in SCANS:
                    crops = (PREPARED / "classification" / split / scan).glob("*.png")
                    expected = {f'{fr["frame"]}_{scan}' for fr in self.frames[split] if scan in fr["visible_pixels"]}
                    self.assertEqual({p.stem for p in crops}, expected)
                total_instances += sum(counts.values())
        self.assertEqual(len(all_pairs), math.comb(len(SCANS), 2))
        self.assertEqual(total_instances, len(self.audit))
        self.assertEqual(len(fingerprints), sum(len(self.frames[s]) for s in SPLITS))

    def test_stratified_sample_raw_masks_depth_labels_crops(self):
        # 2 reproducibly selected frames per mode/split, plus documented low-IoU
        # cases. Read only these raw files; full scans are intentionally avoided.
        rng = random.Random(20261223)
        for split in SPLITS:
            selected = {}
            for mode in MODES:
                candidates = [f for f in self.frames[split] if f["mode"] == mode]
                for fr in rng.sample(candidates, min(2, len(candidates))):
                    selected[fr["frame"]] = fr
            low = {x["frame"] for x in self.export_summary[split]["low_iou"]}
            selected.update({f["frame"]: f for f in self.frames[split] if f["frame"] in low})
            for stem, frame in selected.items():
                with self.subTest(split=split, frame=stem):
                    folder = RAW / split
                    original = folder / "rgb" / f"{stem}.png"
                    rgb = read_image(original, cv2.IMREAD_COLOR)
                    mask = read_image(folder / "mask" / f"{stem}.png", cv2.IMREAD_UNCHANGED)
                    depth = np.load(folder / "depth" / f"{stem}.npy", allow_pickle=False)
                    self.assertEqual(rgb.shape, (self.height, self.width, 3))
                    self.assertEqual(mask.shape, (self.height, self.width))
                    self.assertEqual(mask.dtype, np.uint8)
                    self.assertEqual(depth.shape, mask.shape)
                    self.assertEqual(depth.dtype, np.float32)
                    foreground = mask > 0
                    self.assertTrue(foreground.any())
                    self.assertTrue(np.isfinite(depth[foreground]).all())
                    self.assertTrue((depth[foreground] > 0).all())
                    lo, hi = frame["foreground_depth_range_m"]
                    self.assertAlmostEqual(float(depth[foreground].min()), lo, places=6)
                    self.assertAlmostEqual(float(depth[foreground].max()), hi, places=6)
                    self.assertFalse(foreground[[0, -1], :].any() or foreground[:, [0, -1]].any())
                    area = {SCANS[i - 1]: int(np.count_nonzero(mask == i))
                            for i in np.unique(mask) if i}
                    self.assertEqual(area, frame["visible_pixels"])
                    pairs = []
                    for task in ("yolo9", "yolo3"):
                        image = PREPARED / task / "images" / split / original.name
                        if not os.path.samefile(original, image):
                            self.assertEqual(original.read_bytes(), image.read_bytes())
                        labels = PREPARED / task / "labels" / split / f"{stem}.txt"
                        pairs.append([row.split() for row in labels.read_text().splitlines() if row.strip()])
                    nine, three = pairs
                    self.assertEqual(len(nine), len(three))
                    self.assertEqual(len(nine), len(frame["visible_pixels"]))
                    self.assertEqual(set(int(row[0]) for row in nine), {SCANS.index(s) for s in area})
                    for fine, coarse in zip(nine, three):
                        class_id = int(fine[0])
                        self.assertEqual(int(coarse[0]), class_id // 3)
                        self.assertEqual(fine[1:], coarse[1:])
                        coords = np.asarray([float(n) for n in fine[1:]]).reshape(-1, 2)
                        self.assertGreaterEqual(len(coords), 3)
                        self.assertTrue(np.isfinite(coords).all())
                        self.assertTrue(((coords >= 0) & (coords <= 1)).all())
                        scan = SCANS[class_id]
                        truth = mask == class_id + 1
                        self.assertAlmostEqual(polygon_iou(coords, truth), self.audit[(split, stem, scan)], places=5)
                        crop_path = PREPARED / "classification" / split / scan / f"{stem}_{scan}.png"
                        crop = read_image(crop_path, cv2.IMREAD_COLOR)
                        self.assertTrue(np.array_equal(crop, expected_square_crop(rgb, truth)))


if __name__ == "__main__":
    unittest.main()

