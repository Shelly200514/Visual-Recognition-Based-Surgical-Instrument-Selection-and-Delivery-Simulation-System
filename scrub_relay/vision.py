import cv2
import mujoco as mj
import numpy as np


def capture(model, data):
    with mj.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera="head")
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        return rgb, renderer.render().copy()


def detect(rgb, name, weights=None):
    if weights:
        from ultralytics import YOLO
        result = YOLO(weights)(rgb[:, :, ::-1].copy(), verbose=False, conf=.5)[0]
        for box in result.boxes:
            if result.names[int(box.cls.item())] == name:
                return np.rint(box.xywh[0, :2].cpu().numpy()).astype(int)
    else:
        channel = {"scissors": 0, "forceps": 1, "scalpel": 2}[name]
        src = rgb.astype(np.int16)
        mask = src[:, :, channel] - np.delete(src, channel, axis=2).max(axis=2) > 70
        n, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if n > 1:
            i = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
            if stats[i, cv2.CC_STAT_AREA] >= 15:
                return np.rint(centers[i]).astype(int)
    raise RuntimeError(f"No detection for {name}")


def locate(model, data, name, weights=None):
    rgb, depth = capture(model, data)
    u, v = detect(rgb, name, weights)
    h, w = depth.shape
    z = float(depth[v, u])
    if not 0 < z < 1:
        raise RuntimeError("Depth outside tabletop workspace")
    f = h / (2 * np.tan(np.deg2rad(model.camera("head").fovy[0]) / 2))
    ray = np.array([(u + .5 - w / 2) / f, (h / 2 - v - .5) / f, -1])
    cam = data.camera("head")
    point = cam.xpos + cam.xmat.reshape(3, 3) @ ray * z
    point[2] -= .009  # marker top to grasp centre
    return point
