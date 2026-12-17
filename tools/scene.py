"""Scenes and cameras of the pretrained 3DGS models (cameras.json + point_cloud.ply)."""
import json, os
from pathlib import Path
import numpy as np

SCENES = os.environ.get("GS_SCENES", Path(__file__).resolve().parents[1] / "data/scenes")
OUTDOOR = ["bicycle", "flowers", "garden", "stump", "treehill"]
INDOOR = ["bonsai", "counter", "kitchen", "room"]
ALL = OUTDOOR + INDOOR + ["train", "truck", "drjohnson", "playroom"]


def load_ply(scene):
    """Raw parameters as float32 arrays: xyz, f_dc, f_rest, opacity, scale, rot."""
    with open(f"{SCENES}/{scene}/point_cloud.ply", "rb") as f:
        names = []
        while (line := f.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"): n = int(line.split()[-1])
            if line.startswith("property float"): names.append(line.split()[-1])
        data = np.fromfile(f, np.float32, n * len(names)).reshape(n, len(names))
    i = names.index
    return dict(xyz=data[:, i("x"):i("x") + 3], f_dc=data[:, i("f_dc_0"):i("f_dc_0") + 3],
                f_rest=data[:, i("f_rest_0"):i("f_rest_0") + 45], opacity=data[:, i("opacity")],
                scale=data[:, i("scale_0"):i("scale_0") + 3], rot=data[:, i("rot_0"):i("rot_0") + 4])


def test_cameras(scene):
    """Every 8th view by image name, the test split of the 3DGS paper."""
    cams = sorted(json.load(open(f"{SCENES}/{scene}/cameras.json")), key=lambda c: c["img_name"])
    return cams[::8]


def image_size(scene, cam, res):
    """std: the paper's evaluation size; 4k: 3840 pixels wide."""
    w, h = cam["width"], cam["height"]
    if res == "4k": s = 3840 / w
    elif scene in OUTDOOR: s = 1 / 4
    elif scene in INDOOR: s = 1 / 2
    else: s = min(1, 1600 / w)
    return int(w * s + 0.5), int(h * s + 0.5)


def view_params(cam):
    """View and view-projection matrices as the rasterizer expects them (transposed), in double."""
    c2w = np.eye(4); c2w[:3, :3] = cam["rotation"]; c2w[:3, 3] = cam["position"]
    w2c = np.eye(4); w2c[:3, :3] = c2w[:3, :3].T; w2c[:3, 3] = -c2w[:3, :3].T @ c2w[:3, 3]
    tx, ty = cam["width"] / (2 * cam["fx"]), cam["height"] / (2 * cam["fy"])
    zn, zf = 0.01, 100.0
    p = np.zeros((4, 4)); p[0, 0] = 1 / tx; p[1, 1] = 1 / ty; p[2, 2] = zf / (zf - zn); p[2, 3] = -zf * zn / (zf - zn); p[3, 2] = 1
    return dict(view=w2c.T.astype(np.float32), full=(p @ w2c).T.astype(np.float32),
                campos=c2w[:3, 3].astype(np.float32), tanx=float(np.float32(tx)), tany=float(np.float32(ty)))
