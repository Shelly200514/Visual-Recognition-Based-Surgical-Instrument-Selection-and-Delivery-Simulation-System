from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np
from fetch_model import ROOT

# Coordinates in metres. +X forward, +Y left, +Z up.
TOOLS = {"scissors": (-.30, "1 .04 .03 1"), "forceps": (-.20, ".04 1 .06 1"),
         "scalpel": (-.10, ".05 .10 1 1")}
DROP = np.array([.34, .075, .845])


def build():
    xml = ROOT / "g1_with_hands.xml"
    if not xml.exists():
        raise FileNotFoundError("Run python fetch_model.py first")
    root = ET.parse(xml).getroot()
    root.find("compiler").set("meshdir", (ROOT / "assets").as_posix())
    root.remove(root.find("keyframe"))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient=".48 .48 .48", diffuse=".55 .55 .55")
    ET.SubElement(root.find("asset"), "texture", type="skybox", builtin="gradient",
                  rgb1=".15 .25 .34", rgb2=".45 .55 .65", width="256", height="256")
    world = root.find("worldbody")
    pelvis = world.find("body[@name='pelvis']")
    pelvis.remove(pelvis.find("freejoint"))
    torso = pelvis.find(".//body[@name='torso_link']")
    ET.SubElement(torso, "camera", name="head", pos=".10 0 .40",
                  xyaxes="0 -1 0 .82 0 .57", fovy="66")
    wrist = torso.find(".//body[@name='right_wrist_yaw_link']")
    ET.SubElement(wrist, "site", name="tcp", pos=".145 .045 0", size=".005")
    world.extend(ET.fromstring("""<scene>
      <light pos=".4 -.2 2" dir="0 0 -1" diffuse=".65 .65 .65"/>
      <geom type="plane" size="2 2 .05" rgba=".19 .24 .29 1"/>
      <geom type="box" pos=".36 -.10 .805" size=".16 .31 .02" rgba=".14 .32 .34 1"/>
      <geom type="box" pos=".36 -.10 .40" size=".07 .09 .39" rgba=".42 .5 .55 1"/>
      <geom type="box" pos=".34 .075 .826" size=".11 .06 .001" rgba=".9 .67 .25 1"/>
    </scene>"""))
    for name, (y, color) in TOOLS.items():
        body = ET.SubElement(world, "body", name=name, mocap="true", pos=f".34 {y} .845")
        for sign in [-1, 1] if name != "scalpel" else [0]:
            end = -.008 if name == "scissors" else .002
            ET.SubElement(body, "geom", type="capsule", size=".005",
                          fromto=f"-.075 {.012*sign} 0 .075 {end*sign} 0",
                          rgba=".8 .83 .86 1")
        ET.SubElement(body, "geom", type="box", size=".018 .015 .009", rgba=color)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    for side, angle in [("right", -1.1), ("left", .25)]:
        data.joint(side + "_shoulder_roll_joint").qpos[0] = angle
        data.joint(side + "_elbow_joint").qpos[0] = -.22 if side == "right" else 1.15
    mj.mj_forward(model, data)
    return model, data
