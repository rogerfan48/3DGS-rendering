#!/usr/bin/env python3
"""Downloads the 13 pretrained scenes of the 3DGS paper into data/scenes (9.2 GB).

usage: tools/fetch_scenes.py [scene...]

The official archive (14.7 GB) also holds images this project does not use, so only the needed files are read out of the remote zip with
HTTP range requests. Default source: a mirror whose archive has the same file sizes and CRCs as the official one, which is much slower:
  SCENES_URL=https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip tools/fetch_scenes.py
Finished files are skipped, and zipfile checks the CRC of every file it reads.
"""
import io, os, shutil, sys, time, urllib.request, zipfile
from pathlib import Path

URL = os.environ.get("SCENES_URL", "https://huggingface.co/camenduru/gaussian-splatting/resolve/main/models.zip")
OUT = Path(os.environ.get("GS_SCENES", Path(__file__).resolve().parents[1] / "data/scenes"))


class HttpFile(io.RawIOBase):
    """A remote file that can seek and read."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r: self.size = int(r.headers["Content-Length"])
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos
    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0: return 0
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r: data = r.read()
                break
            except OSError:
                if attempt == 4: raise
                time.sleep(2 ** attempt)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


archive = zipfile.ZipFile(io.BufferedReader(HttpFile(URL), 16 << 20))
for item in archive.infolist():
    scene, name = item.filename.split("/")[0], item.filename.split("/")[-1]
    if not (name in ("cameras.json", "cfg_args") or item.filename.endswith("iteration_30000/point_cloud.ply")): continue
    if sys.argv[1:] and scene not in sys.argv[1:]: continue
    path = OUT / scene / name
    if path.exists() and path.stat().st_size == item.file_size: continue
    path.parent.mkdir(parents=True, exist_ok=True)
    part, start = path.with_suffix(path.suffix + ".part"), time.time()
    with archive.open(item) as src, open(part, "wb") as dst: shutil.copyfileobj(src, dst, 16 << 20)
    part.rename(path)
    print(f"{scene}/{name}  {item.file_size / 1e6:.0f} MB  {time.time() - start:.0f} s", flush=True)
