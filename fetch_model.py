"""Download only the pinned G1 model and referenced meshes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

REV = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
ROOT = Path(__file__).resolve().parent / "models/unitree_g1"
URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REV}/unitree_g1/"


def fetch(name):
    dest = ROOT / name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL + name, timeout=60) as response:
            content = response.read()
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(content)
        tmp.replace(dest)
    return dest


if __name__ == "__main__":
    fetch("LICENSE")
    root = ET.parse(fetch("g1_with_hands.xml"))
    with ThreadPoolExecutor(4) as pool:
        print("Meshes:", len(list(pool.map(fetch, [
            "assets/" + mesh.attrib["file"] for mesh in root.findall("asset/mesh")
        ]))))
