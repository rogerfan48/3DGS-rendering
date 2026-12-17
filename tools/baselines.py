"""Time the reference renderers. The official renderer writes the ground-truth images, the others report their PSNR to them.

usage: baselines.py <official|gsplat|flashgs> <std|4k> <refs per scene> <scene>...
"""
import os, sys, time
import numpy as np
import torch
import scene as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT, OUT = f"{ROOT}/third_party", f"{ROOT}/data"
dev = "cuda"


def official(name, res):
    sys.path.insert(0, f"{EXT}/site-official")
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    p = {k: torch.from_numpy(v.copy()).to(dev) for k, v in S.load_ply(name).items()}
    n = len(p["xyz"])
    shs = torch.cat([p["f_dc"][:, None], p["f_rest"].reshape(n, 3, 15).transpose(1, 2)], 1).contiguous()
    args = dict(means3D=p["xyz"].contiguous(), means2D=torch.zeros_like(p["xyz"]), shs=shs, colors_precomp=None,
                opacities=torch.sigmoid(p["opacity"])[:, None], scales=torch.exp(p["scale"]),
                rotations=torch.nn.functional.normalize(p["rot"]), cov3D_precomp=None)
    def make(cam, w, h):
        v = S.view_params(cam)
        st = GaussianRasterizationSettings(h, w, v["tanx"], v["tany"], torch.zeros(3, device=dev), 1.0,
                                           torch.from_numpy(v["view"]).to(dev), torch.from_numpy(v["full"]).to(dev), 3,
                                           torch.from_numpy(v["campos"]).to(dev), False, False)
        r = GaussianRasterizer(st)
        return lambda: r(**args)[0]
    return make


def gsplat(name, res):
    from gsplat import rasterization
    p = {k: torch.from_numpy(v.copy()).to(dev) for k, v in S.load_ply(name).items()}
    n = len(p["xyz"])
    shs = torch.cat([p["f_dc"][:, None], p["f_rest"].reshape(n, 3, 15).transpose(1, 2)], 1).contiguous()
    args = dict(means=p["xyz"].contiguous(), quats=p["rot"].contiguous(), scales=torch.exp(p["scale"]),
                opacities=torch.sigmoid(p["opacity"]), colors=shs, sh_degree=3, near_plane=0.2)
    def make(cam, w, h):
        v = S.view_params(cam)
        vm = torch.from_numpy(v["view"].T.copy()).to(dev)[None]
        k = torch.tensor([[w / 2 / v["tanx"], 0, w / 2], [0, h / 2 / v["tany"], h / 2], [0, 0, 1]], device=dev)[None]
        return lambda: rasterization(viewmats=vm, Ks=k, width=w, height=h, **args)[0][0].permute(2, 0, 1)
    return make


def flashgs(name, res):
    sys.path.insert(0, f"{EXT}/site-flashgs")  # with flashgs.patch: the original reads and writes out of bounds
    sys.path.insert(0, f"{EXT}/FlashGS")
    import example as F
    sc = F.Scene(torch.device(dev)); sc.loadPly(f"{S.SCENES}/{name}/point_cloud.ply")
    ras = F.Rasterizer(sc, 2 ** 27, 2 ** 20)
    bg = torch.zeros(3)
    def make(cam, w, h):
        c = dict(cam); c["fx"], c["fy"] = cam["fx"] * w / cam["width"], cam["fy"] * h / cam["height"]; c["width"], c["height"] = w, h
        c = F.Camera(c)
        return lambda: ras.forward(sc, c, bg)
    return make


if __name__ == "__main__":
    which, res, nref = sys.argv[1], sys.argv[2], int(sys.argv[3])
    for name in sys.argv[4:]:
        make = dict(official=official, gsplat=gsplat, flashgs=flashgs)[which](name, res)
        cams = S.test_cameras(name)
        keep = set(np.linspace(0, len(cams) - 1, nref).round().astype(int))
        ms = []
        with torch.no_grad():
            for i, cam in enumerate(cams):
                w, h = S.image_size(name, cam, res)
                f = make(cam, w, h)
                f(); torch.cuda.synchronize(); t = []
                for _ in range(5):
                    t0 = time.perf_counter(); img = f(); torch.cuda.synchronize(); t.append(time.perf_counter() - t0)
                ms.append(np.median(t) * 1e3)
                ref = f"{OUT}/refs/{name}_{res}_{i}.f32"
                if which == "official" and i in keep:
                    os.makedirs(f"{OUT}/refs", exist_ok=True)
                    img.cpu().numpy().astype(np.float32).tofile(ref)
                elif which != "official" and os.path.exists(ref):
                    if img.dtype != torch.float32: img = img.view(torch.uint8).permute(2, 0, 1).float() / 255
                    want = torch.from_numpy(np.fromfile(ref, np.float32)).to(dev).reshape(3, h, w)
                    mse = ((img.clamp(0, 1) - want.clamp(0, 1)) ** 2).mean().item()
                    print(f"psnr,{which},{name},{res},{i},{-10 * np.log10(mse):.1f}")
        print(f"{which},{name},{res},{w}x{h},{len(cams)},{np.mean(ms):.3f},{np.min(ms):.3f},{np.max(ms):.3f}", flush=True)
        torch.cuda.empty_cache()
