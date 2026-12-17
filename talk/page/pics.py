"""Makes img/ from the files build/media and tools/analysis/quality.py leave in build/page/ (see talk/README.md)."""
import glob, os
import numpy as np, imageio.v2 as iio
from PIL import Image, ImageDraw
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R, O = "../../build/page/", "img/"
os.makedirs(O, exist_ok=True)
def jpg(im, name, w=None, q=86):
    im = im if isinstance(im, Image.Image) else Image.fromarray(im)
    if w and im.width > w: im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    im.save(f"{O}{name}.jpg", quality=q, optimize=True, progressive=True)
jpg(Image.open(f"{R}full.ppm"), "full", 1280)
for n in ("points", "medium", "full"): Image.open(f"{R}{n}.ppm").crop((690, 170, 970, 450)).resize((560, 560), Image.LANCZOS).save(f"{O}crop_{n}.jpg", quality=90)
gx, gy = np.fromfile(R + "grid.bin", np.int32)
b, a = (np.fromfile(R + f"{n}.bin", np.int32).reshape(gy, gx) for n in ("before", "after"))
print("lists", b.mean(), b.max(), a.mean(), a.max(), b.sum(), a.sum())
stops = np.array([[0x0b,0x14,0x33],[0x3b,0x4f,0xd8],[0x4f,0xc1,0xc6],[0xf7,0xe4,0x63],[0xe8,0x45,0x2c]], float)
def heat(v, top):
    t = np.clip(v / top, 0, 1) * 4; i = np.minimum(t.astype(int), 3); f = (t - i)[..., None]
    return Image.fromarray((stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)).resize((gx * 5, gy * 5), Image.NEAREST)
top = 3000
jpg(heat(b, top), "heat_before", q=90); jpg(heat(a, top), "heat_after", q=90)
# quality: 8-bit difference to the official image, amplified
w, h = 1237, 822
ref = np.clip(np.fromfile("../../data/refs/bicycle_std_0.f32", np.float32).reshape(3, h, w), 0, 1)
to8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(int)
jpg(to8(ref).astype(np.uint8).transpose(1, 2, 0), "q_official")
ours = np.asarray(Image.open(R + "bicycle_std_0.ppm")).astype(int).transpose(2, 0, 1)
for n, x in (("ours", ours), ("flashgs", to8(np.fromfile(R + "q_flashgs.f32", np.float32).reshape(3, h, w))), ("gsplat", to8(np.fromfile(R + "q_gsplat.f32", np.float32).reshape(3, h, w)))):
    d = np.abs(x - to8(ref)).max(0); print(n, "max", d.max(), "mean", d.mean(), "share>=1", (d > 0).mean())
    jpg(np.clip(d * 20, 0, 255).astype(np.uint8), "d_" + n)
# memory order from above: first two principal axes of the middle of the scene
def top(name):
    p = np.fromfile(f"{R}order_{name}.bin", np.float32).reshape(-1, 4)
    return p
p = top("file"); c = np.median(p[:, :3], 0); r = np.percentile(np.linalg.norm(p[:, :3] - c, axis=1), 60)
near = p[np.linalg.norm(p[:, :3] - c, axis=1) < r][:, :3]; _, _, vt = np.linalg.svd(near - near.mean(0), full_matrices=False)
for n in ("file", "morton"):
    q = top(n); uv = (q[:, :3] - c) @ vt[:2].T; k = np.abs(uv).max(1) < r * .95; uv, t = uv[k], q[k, 3] * 4
    im = np.full((640, 640, 3), 0x0b, np.uint8); im[...] = (11, 20, 51)
    i = np.minimum(t.astype(int), 3); f = (t - i)[:, None]; col = stops[1:] ; s4 = np.vstack([stops[1:], [[255, 255, 255]]]); rgb = s4[i] * (1 - f) + s4[i + 1] * f
    xy = ((uv / r / .95 + 1) * 319).astype(int)
    for dx in (0, 1):
        for dy in (0, 1): im[np.minimum(xy[:, 1] + dy, 639), np.minimum(xy[:, 0] + dx, 639)] = rgb
    jpg(im, "order_" + n, q=88); print(n, k.sum())
fs = sorted(glob.glob(R + "orbit_*.ppm"))
with iio.get_writer(O + "orbit.mp4", fps=30, codec="libx264", macro_block_size=8, ffmpeg_params=["-crf", "25", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]) as wr:
    for f in fs: wr.append_data(np.asarray(Image.open(f)))
jpg(Image.open(fs[0]), "orbit")
