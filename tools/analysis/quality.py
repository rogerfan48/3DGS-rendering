import sys; import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f"{ROOT}/tools")
import numpy as np, torch, scene as S, baselines as B
which = sys.argv[1]; name = "bicycle"; cam = S.test_cameras(name)[0]; w, h = S.image_size(name, cam, "std")
with torch.no_grad(): img = getattr(B, which)(name, "std")(cam, w, h)()
if img.dtype != torch.float32: img = img.view(torch.uint8).permute(2, 0, 1).float() / 255
img.cpu().numpy().astype(np.float32).tofile(f"{ROOT}/build/page/q_{which}.f32"); print(which, w, h)
