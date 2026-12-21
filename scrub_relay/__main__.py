import argparse
import time
from contextlib import nullcontext
from .scene import TOOLS, build
from .vision import locate
from .relay import cycle, DT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool", choices=TOOLS, default="forceps")
    parser.add_argument("--weights", help="custom YOLO .pt checkpoint")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    model, data = build()
    target = locate(model, data, args.tool, args.weights)
    print(args.tool, "RGB-D estimate (m)", target.round(4))
    context = nullcontext()
    if not args.headless:
        import mujoco.viewer
        context = mujoco.viewer.launch_passive(model, data)
    with context as viewer:
        if viewer:
            viewer.cam.lookat[:] = [.16, -.08, .89]
            viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 135, -24, 1.85
        last = None
        for state in cycle(model, data, args.tool, target):
            if state != last:
                print(state)
                last = state
            if viewer:
                if not viewer.is_running():
                    return
                viewer.sync()
                time.sleep(DT)
        print("Completed kinematic delivery")
        if viewer:
            time.sleep(2)


if __name__ == "__main__":
    main()
