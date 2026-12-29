"""index.html = template.html + numbers read from the benchmark logs + code excerpts read from the sources."""
import glob, html, json, re
from math import exp, log
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
V = "../../results/"; P = "../../src/"
gmean = lambda v: exp(sum(map(log, v)) / len(v))
NAMES = ["official", "gsplat", "flashgs", "splat"]
ms, psnr = {}, {}
for p in glob.glob(V + "bench_final/*.log"):
    for l in open(p):
        f = l.strip().split(",")
        if f[0] in NAMES and len(f) == 8: ms[f[0], f[1], f[2]] = float(f[5])
        if f[0] == "psnr": psnr.setdefault((f[1], f[3]), []).append(float(f[5]))
        if f[0] == "ref": psnr.setdefault(("splat", f[2]), []).append(float(re.search(r"psnr ([\d.]+)", l)[1]))
D = {"bench": {}, "steps": {}}
for res in ("std", "4k"):
    sc = sorted({k[1] for k in ms}, key=lambda s: -ms["flashgs", s, res] / ms["splat", s, res])
    D["bench"][res] = dict(scenes=[[s] + [ms[n, s, res] for n in NAMES] for s in sc], mean=[gmean([ms[n, s, res] for s in sc]) for n in NAMES],
                           psnr=[None] + [min(psnr[n, res]) for n in NAMES[1:]])
t, st, order, logs = {}, {}, [], glob.glob(V + "ablation/*.log")
for p in logs:
    for l in open(p):
        f = l.strip().split(",")
        if f[0] == "version": v = f[1]; order += [v] if v not in order else []
        if f[0] == "splat": t.setdefault((v, f[2]), []).append(float(f[5]))
        if f[0] == "stages":
            for s in f[4:]:
                k, x = s.rsplit(" ", 1); d = st.setdefault((v, f[2]), {}); d[k] = d.get(k, 0) + float(x) / len(logs)
for res in ("std", "4k"): D["steps"][res] = [dict(id=v, ms=gmean(t[v, res]), stage={k: round(x, 4) for k, x in st[v, res].items()}) for v in order]
rt = {}
for p in glob.glob(V + "ablation_remove/*.log"):
    for l in open(p):
        f = l.strip().split(",")
        if f[0] == "version": v = f[1]
        if f[0] == "splat": rt.setdefault((v, f[2]), {})[f[1]] = float(f[5])
D["remove"] = {}
for res in ("4k", "std"):
    base = rt["splat_final", res]; D["remove"][res] = []
    for v in sorted({k[0] for k in rt} - {"splat_final"}):
        x = [100 * (rt[v, res][s] / base[s] - 1) for s in base]
        D["remove"][res].append([100 * (gmean([rt[v, res][s] / base[s] for s in base]) - 1), min(x), max(x)])
def code(path, start, end):
    s = open(P + path).read(); i = s.index(start); j = s.index(end, i) + len(end); lines = s[i:j].split("\n")
    pad = min(len(x) - len(x.lstrip()) for x in lines[1:] if x.strip()) if not s[i - 1:i] == "\n" else 0
    lines = [lines[0]] + [x[pad:] if i else x for x in lines[1:]] if pad else lines
    if pad: lines[0] = lines[0]
    return html.escape("\n".join(lines))
T = open("template.html").read()
T = T.replace("/*DATA*/", json.dumps(D))
T = T.replace("{{columns}}", code("splat.cuh", "HD bool columns(", "return x0 <= x1;\n}"))
T = T.replace("{{order}}", code("scene.cc", "for (int rank = 0; rank < s.n; rank++)", "(3 * bit + axis);\n        }"))
T = T.replace("{{tall}}", code("renderer.cu", "Outline o = broadcast(own, owner);\n        uint32_t its_slot", "before + count, 31);\n        }"))
T = T.replace("{{blend}}", code("renderer.cu", "for (uint32_t bits = batch_mask[warp][word]", "through[k] -= weight;\n                }\n            }"))
sys.path.insert(0, ".."); import figures as F
M = {"numbers": (F.numbers, "58 個數字分成四組"), "boundary": (F.boundary, "橢球投影成邊緣漸淡的橢圓"), "split": (F.split, "一個 tile 分給 256 條 thread 或四個 warp"), "morton": (F.morton, "檔案順序與 Morton 順序"), "lists": (F.lists, "三種尋找的範圍：整張影像、每個像素、每個 tile"), "interleave": (F.interleave, "把 x 和 y 的 bit 交錯，得到 Morton 編號"), "wait": (F.wait32, "一個 warp 等待大橢圓"), "rule": (F.rule, "小橢圓與大橢圓的分工"), "two": (F.twosteps, "一個 warp 分兩步執行"), "data": (F.data3, "三項資料與迴圈的改動"), "psnr": (F.psnr, "PSNR 的刻度"),
     "tiles": (lambda: F.tiles('<image href="img/full.jpg" x="0" y="60" width="560" height="363" preserveAspectRatio="xMidYMid slice"/>'), "影像、tile 與配對")}
for k, (f, alt) in M.items(): T = T.replace("{{fig:" + k + "}}", f().page(alt, 320 if k in ("wait", "rule") else 820))
def steps(L):
    return '<div class="flow">' + "".join(f'<div>{F.mini(k).page(n, 0)}<b>{i+1}. {n}</b>{"".join(f"<i>{q}</i>" for q in o)}<p>{d}</p></div>' for i, (k, n, o, d) in enumerate(L)) + "</div>"
T = T.replace("{{basic}}", steps([("project","Project","","把 3D 高斯球投影成 2D 橢圓，算出中心、形狀、深度和顏色。"),("emit","Emit","","找出橢圓碰到哪些 tile，每碰到一格就寫一筆<b>配對</b>：tile 編號＋高斯球編號。"),("sort","Sort","","把所有配對先按 tile、再按深度排好。"),("ranges","Ranges","","排序後所有配對在同一個長陣列裡，同一個 tile 的排在一起。這一步記下每個 tile 在陣列中的起點和終點。"),("blend","Blend","","每個 tile 由一個 block 負責，依起點和終點讀自己那一段。每條 thread 算一個像素，由近到遠疊色。")]))
T = T.replace("{{final}}", steps([("cull","Cull","46","用位置和大小排除畫面外的高斯球。能確定在外面的，只讀 16 bytes。"),("setup","Setup","456","對可見的高斯球算出橢圓、深度和顏色，整理成每個 32 bytes 的資料。"),("depthsort","Depth sort","3","把可見的高斯球按深度排序，每個只排一次。"),("emit2","Emit","125","依深度順序產生配對。每筆附上 4-bit 遮罩，大橢圓由整個 warp 分工。"),("tilesort","Tile sort","3","配對只按 tile 編號排序。排序是穩定的，tile 內仍由近到遠。"),("blend2","Blend","26","每個 warp 負責一個 8×8 子區塊，只疊碰到自己區塊的橢圓。")]))
assert "{{" not in T, T[T.index("{{"):][:60]
open("index.html", "w").write(T)
for res in ("std", "4k"): print(res, [round(x, 3) for x in D["bench"][res]["mean"]], D["bench"][res]["psnr"], [round(s["ms"], 3) for s in D["steps"][res]])
print(D["steps"]["4k"][0]["stage"], D["steps"]["4k"][-1]["stage"])
