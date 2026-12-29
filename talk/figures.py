"""Figures of the explanation page. The slides use the same drawings, with the words as editable text boxes."""
import math, random
INK, MUTE, BLUE, ORANGE, GREY, GREEN, LINE, SOFT, PAPER = "#18200F #5B6550 #257DE0 #E2631C #A9B09F #3F9B5B #D3DAC6 #EEF2E6 #FAFBF6".split()
PINK, GOLD, TEAL, PALE = "#C34F8A", "#D9A514", "#00A888", "#F3B08A"
n_ids = [0]
class Fig:
    def __init__(s, w, h): s.w, s.h, s.g, s.l = w, h, "", []
    def r(s, x, y, w, h, f, e="", rx=0): s.g += f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{f}"' + (f' rx="{rx}"' if rx else "") + f' {e}/>'
    def a(s, x1, y1, x2, y2, col=MUTE, w=3):
        a = math.atan2(y2-y1, x2-x1); p = lambda d: f"{x2-15*math.cos(a+d):.1f},{y2-15*math.sin(a+d):.1f}"
        s.g += f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2-9*math.cos(a):.1f}" y2="{y2-9*math.sin(a):.1f}" stroke="{col}" stroke-width="{w}"/><polygon points="{x2:.1f},{y2:.1f} {p(.45)} {p(-.45)}" fill="{col}"/>'
    def ln(s, x1, y1, x2, y2, col=INK, w=2.5, d=""): s.g += f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{w}"' + (f' stroke-dasharray="{d}"' if d else "") + '/>'
    def el(s, cx, cy, rx, ry, rot=0, f=BLUE, o=.5, e=""): s.g += f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx}" ry="{ry}" transform="rotate({rot} {cx:.1f} {cy:.1f})" fill="{f}" fill-opacity="{o}" {e}/>'
    def t(s, x, y, txt, al="c", c="", m=0, z=26, w=None): s.l.append((x, y, txt, al, c, m, z, w))
    def cell(s, x, y, w, h, f, txt, z=26, col=None): s.r(x, y, w, h, f, rx=6); s.t(x+w/2, y+h/2-z*.65, txt, "c", "strong" + ("" if col else " on"), 0, z, w)
    def add(s, f, x, y, k=1):
        s.g += f'<g transform="translate({x} {y}) scale({k})">{f.g}</g>'; s.l += [(x+a*k, y+(b+r[4]*.65)*k-r[4]*.65, *r) for a, b, *r in f.l]
    def page(s, alt, mw=820):
        al = dict(l="start", c="middle", r="end"); o = f'<svg viewBox="0 0 {s.w} {s.h}" role="img" aria-label="{alt}" style="min-width:{mw}px">' + s.g.replace(f'"{INK}"', '"var(--ink)"').replace(f'"{MUTE}"', '"var(--mute)"').replace(f'"{SOFT}"', '"var(--tile)"').replace(f'"{PAPER}"', '"var(--bg)"').replace(f'"{LINE}"', '"var(--line)"')
        for x, y, txt, a, c, m, z, w in s.l:
            o += f'<text x="{x:.1f}" y="{y+z*1.02:.1f}" text-anchor="{al[a]}" style="font-size:{z}px;' + ("font-weight:700;" if "strong" in c else "") + ("fill:#fff;" if " on" in c else "fill:var(--mute);" if m else "") + f'">{txt}</text>'
        return o + "</svg>"
    def glow(s, cx, cy, rx, ry, rot, col, peak=.95, reach=3.2):
        n_ids[0] += 1; i = f"g{n_ids[0]}"; st = "".join(f'<stop offset="{k/8}" stop-color="{col}" stop-opacity="{peak*math.exp(-(k/8*reach)**2/2) if k<8 else 0:.3f}"/>' for k in range(9))
        s.g += f'<defs><radialGradient id="{i}">{st}</radialGradient></defs><ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" transform="rotate({rot} {cx} {cy})" fill="url(#{i})"/>'
class O:                                    # same formulas as splat.cuh
    def __init__(s, x, y, ang, l, sh, op):
        c, n = math.cos(ang), math.sin(ang); s.x, s.y = x, y
        s.xx, s.yy, s.xy = l*l*c*c + sh*sh*n*n + .3, l*l*n*n + sh*sh*c*c + .3, (l*l - sh*sh)*c*n
        det = s.xx*s.yy - s.xy**2; s.L = 2*math.log(255*op); s.sl = s.xy/s.yy; s.ia = det/s.yy; s.lean = s.xy*math.sqrt(s.L/s.xx); m = (s.xx+s.yy)/2
        s.rad = math.ceil(3*math.sqrt(m + math.sqrt(max(.1, m*m - det))))
    def cols(s, y0, y1):
        cl = lambda v: min(y1 - s.y, max(y0 - s.y, v)); r, l = cl(s.lean), cl(-s.lean); f = lambda d: (s.L - d*d/s.yy)*s.ia
        if f(r) < 0 or f(l) < 0: return None
        a, b = math.ceil(s.x + s.sl*l - math.sqrt(f(l))), math.floor(s.x + s.sl*r + math.sqrt(f(r))); return (a, b) if a <= b else None
    def path(s, k=1):
        H = math.sqrt(s.L*s.yy); pts = []
        for sg, rg in ((1, range(41)), (-1, range(40, -1, -1))):
            for i in rg: d = -H*math.cos(math.pi*i/40); pts.append(f"{k*(s.x+s.sl*d+sg*math.sqrt(max(0,(s.L-d*d/s.yy)*s.ia))):.1f},{k*(s.y+d):.1f}")
        return "M" + "L".join(pts) + "Z"

def numbers():                              # the 58 numbers of one Gaussian
    f = Fig(1664, 640); x = 0; G = [(3, BLUE, 200), (6, GREEN, 600), (1, GOLD, 1010), (48, PINK, 1420)]
    for n, c, mid in G:
        x0 = x
        for _ in range(n): f.r(x, 0, 23, 54, c, rx=3); x += 27
        f.ln(x0, 66, x-4, 66, c, 4); f.ln((x0+x-4)/2, 66, (x0+x-4)/2, 92, c, 3); f.ln((x0+x-4)/2, 92, mid, 128, c, 3); f.ln(mid, 128, mid, 150, c, 3); x += 32
    for n, name, sub, (k, c, mid) in zip((3, 6, 1, 48), ("位置", "形狀", "不透明度", "顏色"), ("中心的 x、y、z", "三個軸的長短與方向", "0 透明，1 不透明", "從不同方向看，顏色不同"), G):
        f.t(mid, 500, f"{name}　{n} 個", "c", "strong", 0, 34, 380); f.t(mid, 556, sub, "c", "", 1, 27, 400)
    cx, cy = 180, 400                      # position
    f.a(cx, cy, cx+190, cy); f.a(cx, cy, cx, cy-210); f.a(cx, cy, cx-110, cy+70); f.ln(cx+110, cy-130, cx+110, cy, BLUE, 2.5, "8 6"); f.ln(cx+110, cy-130, cx, cy-130, BLUE, 2.5, "8 6"); f.el(cx+110, cy-130, 15, 15, 0, BLUE, 1)
    f.el(600, 320, 150, 62, -25, GREEN, .35, f'stroke="{GREEN}" stroke-width="3"'); f.el(600, 320, 60, 62, -25, GREEN, .25)
    for a, l in ((-25, 150), (65, 62), (200, 40)): f.a(600, 320, 600+l*math.cos(math.radians(a)), 320+l*math.sin(math.radians(a)), INK, 3.5)
    for i, o in enumerate((.15, .5, 1)): f.el(890+i*120, 320, 46, 78, 0, GOLD, o, f'stroke="{GOLD}" stroke-width="2.5"')
    mx, my = 1420, 320
    for a, c in ((200, "#E8742C"), (270, "#C34F8A"), (340, "#5B6FD6")):
        ux, uy = math.cos(math.radians(a)), math.sin(math.radians(a)); f.a(mx+150*ux, my+20+150*uy, mx+82*ux, my+20+82*uy, c, 4); f.r(mx+185*ux-20, my+20+172*uy-20, 40, 40, c, rx=6)
    f.el(mx, my+20, 70, 70, 0, "#C34F8A", .75); f.el(mx-22, my+12, 44, 52, 0, "#E8742C", .6); f.el(mx+26, my+14, 38, 50, 0, "#5B6FD6", .6)
    return f

def boundary():                             # projection, soft splat with its edge, and the profile
    f = Fig(1664, 560)
    f.el(90, 250, 78, 44, -35, GREEN, .45, f'stroke="{GREEN}" stroke-width="3"'); f.g += f'<polygon points="260,120 400,60 400,400 260,460" fill="{SOFT}" stroke="{INK}" stroke-width="2.5"/>'
    f.a(160, 250, 248, 258); f.glow(330, 258, 62, 26, -38, BLUE); f.t(90, 480, "3D 橢球", "c", "strong", 0, 28); f.t(330, 480, "畫面上的橢圓", "c", "strong", 0, 28)
    f.a(430, 258, 520, 258); cx, cy = 770, 250; f.glow(cx, cy, 225, 92, -25, BLUE)
    f.el(cx, cy, 225, 92, -25, BLUE, 0, f'stroke="{ORANGE}" stroke-width="4"'); u, v = math.cos(math.radians(-25)), math.sin(math.radians(-25))
    f.ln(cx, cy, cx+290*u, cy+290*v, INK, 2.5, "9 7"); f.t(cx, 480, "中間濃、邊緣淡", "c", "strong", 0, 28); f.t(cx-150, 48, "邊界", "c", "strong", 0, 26); f.ln(cx-140, 88, cx-128, 218, ORANGE, 2.5)
    x0, y0, W, H = 1120, 400, 470, 310; f.a(x0, y0, x0+W+30, y0); f.a(x0, y0, x0, y0-H-30); e = .7*W
    pts = [(x0+W*i/60, y0-H*math.exp(-((i/60*W/e)*2.05)**2/2)) for i in range(61)]; yb = y0-H*math.exp(-2.05**2/2)
    inn = [p for p in pts if p[0] <= x0+e]; f.g += f'<path d="M{x0},{y0}' + "".join(f"L{a:.1f},{b:.1f}" for a, b in inn) + f'L{x0+e:.1f},{y0}Z" fill="{BLUE}" fill-opacity=".3"/><path d="M' + "L".join(f"{a:.1f},{b:.1f}" for a, b in pts) + f'" fill="none" stroke="{BLUE}" stroke-width="5"/>'
    f.ln(x0, yb, x0+W, yb, INK, 2.5, "9 7"); f.ln(x0+e, y0-H*.62, x0+e, y0, ORANGE, 4); f.t(x0+12, 40, "濃度", "l", "", 1); f.t(x0+W+30, 412, "離中心的距離", "r", "", 1)
    f.t(x0+e, y0-H*.62-42, "邊界", "c", "strong"); f.t(x0+W+20, yb-40, "1/255", "r", "strong"); f.t(x0+e+20, 250, "邊界外視為 0", "l", "", 1, 24); f.t(x0+W/2, 480, "濃度低於 1/255 的像素不計算", "c", "strong", 0, 28)
    return f

def blending():
    al, co = [.55, .4, .6, .5, .7], [ORANGE, GREEN, BLUE, PINK, GOLD]; f = Fig(1664, 500); T, rgb = 1, [0]*3; f.t(50, 173, "相機", "c", "strong"); f.a(96, 190, 160, 190)
    for i, a in enumerate(al):
        X = 220 + i*215; f.el(X, 190, 40, 125, 0, co[i], a, f'stroke="{co[i]}" stroke-width="3"'); w = a*T; rgb = [q + w*int(co[i][1+2*j:3+2*j], 16) for j, q in enumerate(rgb)]; T *= 1-a
        f.r(X+54, 190-55*T, 108, 110*T+1, "#C9E265"); f.t(X, 14, f"{a:.2f}", "c", "", 0, 28); f.t(X, 340, f"{w:.2f}", "c", "strong", 0, 28); f.t(X+108, 400, f"{T:.2f}", "c", "", 1, 28)
    f.t(50, 14, "濃度", "c", "", 1); f.t(50, 340, "貢獻", "c", "", 1); f.t(50, 400, "剩下的光", "c", "", 1); f.a(1262, 190, 1340, 190)
    f.r(1390, 110, 160, 160, "#%02X%02X%02X" % tuple(round(q) for q in rgb), rx=8); f.t(1470, 284, "這個像素的顏色", "c", "strong"); return f

def tiles(img):                             # image -> tile -> pixels, and what an entry is
    f = Fig(1664, 600); f.g += img; w, h = 560, 363
    for i in range(1, 14): f.ln(i*40, 60, i*40, 60+h, "#FFFDF8", 1.2)
    for i in range(1, 10): f.ln(0, 60+i*40, w, 60+i*40, "#FFFDF8", 1.2)
    f.r(320, 180, 40, 40, "none", f'stroke="{ORANGE}" stroke-width="5"'); f.ln(360, 180, 680, 60, ORANGE, 2.5); f.ln(360, 220, 680, 372, ORANGE, 2.5)
    for y in range(16):
        for x in range(16): f.r(680+x*19.5, 60+y*19.5, 18, 18, "#9CC3EE")
    f.r(678, 58, 315, 315, "none", f'stroke="{ORANGE}" stroke-width="4"'); f.t(280, 8, "影像切成很多格", "c", "strong", 0, 28); f.t(836, 8, "一格＝一個 tile", "c", "strong", 0, 28); f.t(836, 390, "16 × 16 像素", "c", "", 1); f.t(280, 440, "4K 影像約有 38,000 個 tile", "c", "", 1)
    x0, y0, s = 1130, 60, 156; A, B = O(x0+120, y0+122, -.8, 42, 8, .6), O(x0+150, y0+60, .06, 40, 11, .6)
    hit = lambda o, i: (lambda c: c and c[1] >= x0+i%2*s and c[0] < x0+i%2*s+s)(o.cols(y0+i//2*s, y0+i//2*s+s-1))
    for i in range(4): f.r(x0+i%2*s, y0+i//2*s, s-3, s-3, SOFT, f'stroke="{GREY}" stroke-width="2"'); f.t(x0+i%2*s+18, y0+i//2*s+4, str(i), "c", "strong", 1, 24)
    for o, c in ((A, BLUE), (B, ORANGE)): f.g += f'<path d="{o.path()}" fill="{c}" fill-opacity=".5" stroke="{c}" stroke-width="3"/>'
    f.t(A.x-36, A.y+22, "A", "c", "strong"); f.t(B.x-40, B.y-21, "B", "c", "strong"); f.t(x0+156, 8, "橢圓碰到哪幾格", "c", "strong", 0, 28)
    ent = [(i, n, c) for n, o, c in (("A", A, BLUE), ("B", B, ORANGE)) for i in range(4) if hit(o, i)]
    f.a(1456, 215, 1500, 215)
    for k, (i, n, c) in enumerate(ent): f.cell(1516, 60+k*62, 100, 52, c, f"{i} {n}", 28)
    f.t(1566, 8, "配對", "c", "strong", 0, 28); f.t(1390, 440, "每碰到一格，記一筆：tile 編號＋高斯球", "c", "", 1); assert [e[:2] for e in ent] == [e[:2] for e in E5], ent; return f

E5 = [(0,"A",BLUE),(1,"A",BLUE),(2,"A",BLUE),(0,"B",ORANGE),(1,"B",ORANGE)]
def mini(kind):                             # 300 x 260 pictures of the pipeline steps
    f = Fig(300, 260); S = sorted(E5)
    if kind == "project":
        f.el(62, 92, 34, 34, 0, BLUE, .6); f.el(86, 178, 20, 20, 0, ORANGE, .8); f.a(120, 130, 166, 130); f.r(180, 50, 104, 160, "none", f'stroke="{GREY}" stroke-width="2.5"'); f.el(236, 112, 36, 14, -35, BLUE, .7); f.el(226, 176, 22, 9, 20, ORANGE, .8)
    elif kind in ("emit", "emit2"):
        o = O(150, 130, -.7, 30, 8, .6); s = 50
        for i in range(20):
            x, y = i%5*s+25, i//5*s+30; c = o.cols(y, y+s-1); h = c and c[1] >= x and c[0] < x+s; f.r(x+1, y+1, s-2, s-2, "#8DBBF0" if h else SOFT)
            if kind == "emit2":
                for k in range(4): cc = o.cols(y+k//2*25, y+k//2*25+24); X = x+k%2*25; (cc and cc[1] >= X and cc[0] < X+25) and f.r(X+2, y+k//2*25+2, 21, 21, BLUE)
        f.g += f'<path d="{o.path()}" fill="none" stroke="{INK}" stroke-width="3.5"/>'
    elif kind in ("sort", "tilesort"):
        for k, (i, n, c) in enumerate([E5[3], E5[1], E5[0], E5[4], E5[2]] if kind == "sort" else E5): f.cell(18, 12+k*48, 92, 40, c, f"{i} {n}", 24)
        f.a(124, 130, 176, 130)
        for k, (i, n, c) in enumerate(S): f.cell(190, 12+k*48, 92, 40, c, f"{i} {n}", 24)
    elif kind == "ranges":                  # where each tile's part of the sorted list starts and ends
        for k, (i, n, c) in enumerate(S): f.cell(44, 12+k*48, 84, 40, c, f"{i} {n}", 24); f.t(22, 18+k*48, str(k), "c", "", 1, 22)
        for i, (u, v) in enumerate(((0, 1), (2, 3), (4, 4))):
            y0, y1 = 14+u*48, 50+v*48; f.g += f'<path d="M140 {y0}H154V{y1}H140" fill="none" stroke="{INK}" stroke-width="3"/>'; f.t(168, (y0+y1)/2-34, f"tile {i}", "l", "strong", 0, 25); f.t(168, (y0+y1)/2, f"{u} 到 {v}" if u != v else f"{u}", "l", "", 1, 24)
    elif kind == "blend":
        for k, c in enumerate((GOLD, PINK, BLUE, ORANGE)): f.r(44+k*38, 24+k*36, 102, 102, c, 'fill-opacity=".62"', 5)
        f.a(40, 236, 148, 236) if 0 else None
    elif kind == "cull":
        f.g += f'<polygon points="36,130 264,24 264,236" fill="#DCEAFB" stroke="{BLUE}" stroke-width="3"/>'; f.r(14, 112, 34, 36, INK, rx=5)
        for x, y, i in ((150,122,1),(206,92,1),(214,160,1),(176,158,1),(240,128,1),(96,44,0),(120,220,0),(60,200,0),(172,18,0),(84,88,0)): f.el(x, y, 13, 9, x, BLUE if i else GREY, .95)
    elif kind == "setup":
        f.el(76, 92, 52, 22, -32, BLUE, .55, f'stroke="{BLUE}" stroke-width="3"'); f.el(76, 92, 5, 5, 0, INK, 1); f.a(150, 92, 186, 92)
        for k, (n, w, c) in enumerate((("位置", 76, BLUE), ("形狀", 76, GREEN), ("顏色", 76, PINK))): f.cell(200, 26+k*50, w+8, 42, c, n, 24)
        f.t(150, 196, "整理成 32 bytes", "c", "strong", 0, 25)
    elif kind == "depthsort":
        for k, (n, c) in enumerate((("C", GREEN), ("A", BLUE), ("B", ORANGE))): f.cell(30, 34+k*62, 74, 50, c, n, 28)
        f.a(124, 120, 176, 120)
        for k, (n, c) in enumerate((("A", BLUE), ("B", ORANGE), ("C", GREEN))): f.cell(190, 34+k*62, 74, 50, c, n, 28)
        f.t(227, 0, "近", "c", "", 1, 24); f.t(227, 222, "遠", "c", "", 1, 24)
    elif kind == "blend2":
        for i, c in enumerate((BLUE, TEAL, ORANGE, "#8B79E6")): f.r(45+i%2*107, 25+i//2*107, 103, 103, c, 'fill-opacity=".75"'); f.t(96+i%2*107, 60+i//2*107, f"warp {i}", "c", "strong on", 0, 24)
    return f

def grid(mode, k, op=.6, x0=7, nx=26, y0=2, ny=21):          # tiles of the official square, or of the ellipse
    o = O(323, 197, -32*math.pi/180, 44, 4, op); f = Fig(round(nx*16*k), round(ny*16*k)); f.n = 0
    for y in range(y0, y0+ny):
        c = o.cols(y*16, y*16+15)
        for x in range(x0, x0+nx):
            inb = int((o.x-o.rad)/16) <= x < int((o.x+o.rad+15)/16) and int((o.y-o.rad)/16) <= y < int((o.y+o.rad+15)/16); hit = inb and c and c[1] >= x*16 and c[0] <= x*16+15
            on = hit or (inb and mode != "ours"); f.n += bool(on); f.r((x-x0)*16*k+1, (y-y0)*16*k+1, 16*k-2, 16*k-2, BLUE if hit else PALE if on else SOFT)
    if mode != "ours": f.g += f'<circle cx="{(o.x-x0*16)*k:.1f}" cy="{(o.y-y0*16)*k:.1f}" r="{o.rad*k:.1f}" fill="none" stroke="{INK}" stroke-width="3" stroke-dasharray="11 8"/>'
    f.g += f'<g transform="translate({-x0*16*k:.1f} {-y0*16*k:.1f})"><path d="{o.path(k)}" fill="none" stroke="{INK}" stroke-width="4"/></g>'; return f

def split():                                # one tile: 256 threads, or four warps
    f = Fig(1664, 560); s = 28; W = [BLUE, TEAL, ORANGE, "#8B79E6"]
    for p, X in enumerate((90, 1126)):
        o = O(X+345, 160, .5, 24, 8, .6); cnt = [0]*4
        for y in range(16):
            c = o.cols(56+y*s, 56+y*s+s-1)
            for x in range(16):
                if c and c[1] >= X+x*s and c[0] < X+x*s+s: cnt[y//8*2+x//8] += 1
        for y in range(16):
            for x in range(16): q = y//8*2+x//8; f.r(X+x*s+1, 57+y*s, s-2, s-2, "#8DBBF0" if p == 0 else "#8DBBF0" if cnt[q] else "#DFE4D6")
        f.g += f'<path d="{o.path()}" fill="{INK}" fill-opacity=".15" stroke="{INK}" stroke-width="4"/>'
        if p:
            f.ln(X+224, 50, X+224, 510, INK, 4); f.ln(X-6, 280, X+454, 280, INK, 4)
            for q in range(4): f.t(X+(112 if q%2 == 0 else 336), 222 if q < 2 else 440, f"warp {q}" + ("" if cnt[q] else "　跳過"), "c", "strong" if cnt[q] else "", 0 if cnt[q] else 1, 25)
            f.act = sum(1 for q in cnt if q)
    f.t(314, 2, "基本版：256 條 thread，各算 1 個像素", "c", "strong", 0, 28); f.t(1350, 2, "最終版：4 個 warp，各算 8×8 像素", "c", "strong", 0, 28)
    f.t(314, 516, "256 個像素全部計算", "c", "strong", 0, 28); f.t(1350, 516, f"只計算 {f.act*64} 個像素", "c", "strong", 0, 28)
    f.a(720, 270, 940, 270, INK, 5); f.t(830, 206, "1 個 tile", "c", "", 1); f.t(830, 300, "1 warp ＝", "c", "", 1); f.t(830, 336, "32 條 thread", "c", "", 1); return f

def morton_code(x, y): return sum(((x >> b & 1) << 2*b) | ((y >> b & 1) << 2*b+1) for b in range(3))
def morton():
    f = Fig(1664, 640); rnd = random.Random(7); perm = list(range(64)); rnd.shuffle(perm); s = 50
    for p, X in enumerate((150, 1114)):
        code = (lambda x, y: perm[y*8+x]) if p == 0 else morton_code; pos = {code(x, y): (x, y) for x in range(8) for y in range(8)}; need = lambda x, y: 2 <= x < 6 and y < 4
        for x in range(8):
            for y in range(8): f.r(X+x*s+1, 50+y*s+1, s-2, s-2, "#A9CDF5" if need(x, y) else SOFT)
        pts = [(X+pos[k][0]*s+s/2, 50+pos[k][1]*s+s/2) for k in range(64)]
        f.g += f'<polyline points="{" ".join(f"{a:.0f},{b:.0f}" for a, b in pts)}" fill="none" stroke="{ORANGE}" stroke-width="{2 if p == 0 else 4}" stroke-linejoin="round" stroke-opacity="{.65 if p == 0 else 1}"/>'
        f.r(X+2*s, 50, 4*s, 4*s, "none", f'stroke="{BLUE}" stroke-width="5"'); sx = X-150 if p == 0 else X-154
        for k in range(64): f.r(sx+k*11, 520, 9.5, 44, BLUE if need(*pos[k]) else "#D3DAC6")
        f.t(X+200, 0, ("檔案原本的順序", "Morton 順序")[p], "c", "strong", 0, 30); f.t(sx, 474, "在記憶體中的位置", "l", "", 1); f.t(sx+704, 576, ("需要的資料散在各處", "需要的資料集中成幾段")[p], "r", "strong", 0, 27)
    f.t(846, 130, "藍框", "c", "strong"); f.t(846, 166, "相機看到的範圍", "c", "", 1); f.t(846, 246, "橘線", "c", "strong"); f.t(846, 282, "儲存的先後順序", "c", "", 1); return f

def interleave():                           # the Morton index of a cell: the bits of x and y in turn
    f = Fig(1664, 626); s = 100; X, Y = 70, 50; code = lambda x, y: sum(((x >> b & 1) << 2*b) | ((y >> b & 1) << 2*b+1) for b in range(2)); at = {code(x, y): (x, y) for x in range(4) for y in range(4)}; near = range(4, 8)
    for k, (x, y) in at.items(): f.r(X+x*s+1, Y+y*s+1, s-2, s-2, BLUE if k in near else SOFT)
    f.g += f'<polyline points="{" ".join(f"{X+x*s+58},{Y+y*s+60}" for k, (x, y) in sorted(at.items()))}" fill="none" stroke="{ORANGE}" stroke-width="4" stroke-linejoin="round"/>'
    f.r(X+2*s, Y+s, s, s, "none", f'stroke="{INK}" stroke-width="5"')
    for k, (x, y) in at.items(): f.t(X+x*s+12, Y+y*s+6, str(k), "l", "strong on" if k in near else "strong", 0, 26)
    for i in range(4): f.t(X+i*s+s/2, 6, str(i), "c", "", 1, 26); f.t(X-28, Y+i*s+32, str(i), "c", "", 1, 26)
    f.t(X+4*s+24, 6, "x", "c", "strong", 0, 26); f.t(X-28, Y+4*s+4, "y", "c", "strong", 0, 26)
    w, g, B = 92, 28, 940; col = lambda i: B+i*(w+g)
    for y, n, c, bits in ((60, "x = 2", GREEN, ((1, 1), (3, 0))), (170, "y = 1", PINK, ((0, 0), (2, 1)))):
        f.t(B-40, y+18, n, "r", "strong", 0, 34)
        for i, b in bits: f.cell(col(i), y, w, 74, c, str(b), 36); f.a(col(i)+w/2, y+82, col(i)+w/2, 338)
    f.t(B-40, 366, "整數", "r", "strong", 0, 34)
    for i, b in enumerate((0, 1, 1, 0)): f.cell(col(i), 348, w, 74, (PINK, GREEN)[i % 2], str(b), 36)
    f.t(col(4)+6, 362, "= 6", "l", "strong", 0, 40)
    f.t(X, 500, "在記憶體中的順序", "l", "", 1)
    for k in range(16): f.r(X+k*95, 546, 91, 62, BLUE if k in near else SOFT, f'stroke="{INK}" stroke-width="5"' if k == 6 else ""); f.t(X+k*95+45, 559, str(k), "c", "strong on" if k in near else "strong", 0, 26)
    return f

def balance():
    f = Fig(1664, 500); C = [BLUE, TEAL, ORANGE, "#8B79E6"]; o = O(170, 235, -1.15, 62, 15, .6); s = 48
    for y in range(8):
        c = o.cols(40+y*s, 40+y*s+s-1); f.r(20, 40+y*s, 300, s-3, SOFT)
        if c: x0, x1 = (c[0]-20)//s*s+20, (c[1]-20)//s*s+20+s; f.r(x0, 40+y*s, x1-x0-2, s-3, C[y%4], 'fill-opacity=".6"'); f.t(336, 46+y*s, f"thread {y}", "l", "", 1, 24)
    f.g += f'<path d="{o.path()}" fill="none" stroke="{INK}" stroke-width="4"/>'; f.t(170, -6, "一條 thread 負責一列", "c", "strong", 0, 27)
    R = [2,3,1,4,2,1,3,2,2,100,1,2,3,1,2,4,1,2,3,2,1,2,3,1,4,2,1,2,3,2,1,2]; k, b = 3.5, 424
    for i, v in enumerate(R):
        x = 530+i*16; f.r(x, b-v*k, 13, v*k, ORANGE if v > 4 else BLUE); w = 0 if v > 4 else v; ex = 4 if i < 4 else 3; x = 1140+i*16
        if w: f.r(x, b-w*k, 13, w*k, BLUE)
        f.r(x, b-(w+ex)*k-2, 13, ex*k, ORANGE)
    f.ln(530, b-100*k-3, 1042, b-100*k-3, INK, 2.5, "11 8"); f.ln(1140, b-8*k-5, 1652, b-8*k-5, INK, 2.5, "11 8"); f.t(786, -6, "分工前", "c", "strong", 0, 27); f.t(1396, -6, "分工後", "c", "strong", 0, 27)
    f.t(716, 84, "做完 100 列才結束", "l", "", 0, 26); f.t(1396, 342, "做完 8 列就結束", "c", "", 0, 26); f.t(786, 436, "32 條 thread", "c", "", 1); f.t(1396, 436, "32 條 thread", "c", "", 1); return f

def data3():
    f = Fig(1664, 470)
    f.t(250, 0, "顏色改用 16-bit 浮點數", "c", "strong", 0, 30); f.r(20, 110, 460, 62, GREY, rx=6); f.t(250, 124, "192 bytes", "c", "strong"); f.r(20, 220, 230, 62, BLUE, rx=6); f.t(135, 234, "96 bytes", "c", "strong on"); f.t(250, 400, "每個高斯球的顏色資料減半", "c", "", 1)
    f.t(832, 0, "先排除畫面外的高斯球", "c", "strong", 0, 30); f.add(mini("cull"), 652, 60, 1.2); f.t(832, 400, "灰色：只讀 16 bytes 就排除", "c", "", 1)
    f.t(1414, 0, "疊色的內迴圈不用 if", "c", "strong", 0, 30)
    for g, (y, n) in enumerate(((84, "有 if：兩種情況輪流執行"), (250, "沒有 if：一起執行"))):
        f.t(1184, y-10, n, "l", "", 0, 25)
        for i in range(16):
            for seg in range(2 if g == 0 else 1):
                on = (i*7 % 3 != 0) == (seg == 0) or g; f.r(1184+seg*236, y+30+i*6.2, 228, 5, BLUE if on else "#DFE4D6")
    f.t(1414, 400, "所有 thread 走同一條路徑", "c", "", 1); return f

def psnr(scale_only=False):
    f = Fig(1664, 190); X = lambda d: 80 + (d-40)*1500/60; f.ln(X(40), 60, X(100), 60, INK, 4)
    for d, e, n in ((40, "2.6", "細看可以看出"), (60, "0.26", "看不出差異"), (80, "0.026", ""), (100, "0.0026", "")):
        f.ln(X(d), 46, X(d), 74, ORANGE if d == 60 else INK, 6 if d == 60 else 3); f.t(X(d), 0, f"{d} dB", "c", "strong", 0, 28); f.t(X(d), 84, f"平均差 {e}", "c", "", 0, 26, 260); n and f.t(X(d), 124, n, "c", "", 1, 25, 260)
    return f

W4 = [BLUE, TEAL, ORANGE, "#8B79E6"]
def lists():                                # look for splats once for the image, for every pixel, or for every tile
    f = Fig(1664, 420)
    for p, (n, a) in enumerate((("整張影像一起找", "每個像素都要檢查全部高斯球"), ("每個像素各自找", "要分 980 萬組，太慢"), ("每個 tile 各自找", "只要分 38,000 組"))):
        x = 62+p*560; f.t(x+210, 0, n, "c", "strong", 0, 30); m = (1, 24, 6)[p]; w, h = 420/m, 280/(m*2//3 or 1)
        for i in range(m):
            for j in range(m*2//3 or 1): f.r(x+i*w+1, 60+j*h+1, w-2, h-2, "#CFE2F8" if p < 2 else "#8DBBF0")
        f.r(x, 60, 420, 280, "none", f'stroke="{BLUE if p == 2 else GREY}" stroke-width="{5 if p == 2 else 3}"')
        f.t(x+210, 368, a, "c", "", 0, 30)
    return f
def half(ours):                             # one tile in the basic version, or split among four warps
    f = Fig(700, 500); s = 26; X = 142; o = O(X+310, 130, .5, 22, 7, .6); n = [0]*4
    for y in range(16):
        c = o.cols(20+y*s, 20+y*s+s-1)
        for x in range(16):
            if c and c[1] >= X+x*s and c[0] < X+x*s+s: n[y//8*2+x//8] += 1
    for y in range(16):
        for x in range(16): f.r(X+x*s+1, 21+y*s, s-2, s-2, "#8DBBF0" if not ours or n[y//8*2+x//8] else "#DFE4D6")
    f.g += f'<path d="{o.path()}" fill="{INK}" fill-opacity=".15" stroke="{INK}" stroke-width="4"/>'
    if ours:
        f.ln(X+208, 14, X+208, 442, INK, 4); f.ln(X-6, 228, X+422, 228, INK, 4)
        for q in range(4): f.t(X+(104 if q%2 == 0 else 312), 182 if q < 2 else 392, f"warp {q}" + ("" if n[q] else "　跳過"), "c", "strong" if n[q] else "", 0 if n[q] else 1, 25)
    f.t(350, 452, f"計算 {64*sum(map(bool, n))} 個像素" if ours else "256 條 thread，計算 256 個像素", "c", "strong", 0, 30); return f
def stored(p):                               # storage order on a grid, and where the needed data lies in memory
    f = Fig(760, 500); rnd = random.Random(7); perm = list(range(64)); rnd.shuffle(perm); s = 40; X = 40
    code = (lambda x, y: perm[y*8+x]) if p == 0 else morton_code; pos = {code(x, y): (x, y) for x in range(8) for y in range(8)}; need = lambda x, y: 2 <= x < 6 and y < 4
    for x in range(8):
        for y in range(8): f.r(X+x*s+1, 10+y*s+1, s-2, s-2, "#A9CDF5" if need(x, y) else SOFT)
    f.g += f'<polyline points="{" ".join(f"{X+pos[k][0]*s+s/2:.0f},{10+pos[k][1]*s+s/2:.0f}" for k in range(64))}" fill="none" stroke="{ORANGE}" stroke-width="{2 if p == 0 else 4}" stroke-linejoin="round" stroke-opacity="{.65 if p == 0 else 1}"/>'
    f.r(X+2*s, 10, 4*s, 4*s, "none", f'stroke="{BLUE}" stroke-width="5"')
    f.r(420, 62, 28, 28, "none", f'stroke="{BLUE}" stroke-width="5"'); f.t(464, 58, "相機看到的範圍", "l", "", 0, 27); f.ln(418, 140, 450, 140, ORANGE, 5); f.t(464, 122, "存放的順序", "l", "", 0, 27)
    for k in range(64): f.r(28+k*11, 400, 9.5, 46, BLUE if need(*pos[k]) else "#D3DAC6")
    f.t(28, 354, "在記憶體中的位置", "l", "", 1); f.t(732, 456, ("需要的資料散在各處", "需要的資料集中成幾段")[p], "r", "strong", 0, 27); return f
ROWS32 = [2,3,1,4,2,1,3,2,2,100,1,2,3,1,2,4,1,2,3,2,1,2,3,1,4,2,1,2,3,2,1,2]
def wait32():                               # rows of work per thread when one thread owns a splat
    f = Fig(760, 480); k, b = 3.5, 400
    for i, v in enumerate(ROWS32): f.r(60+i*20, b-v*k, 16, v*k, ORANGE if v > 4 else BLUE)
    f.ln(56, b-100*k-3, 704, b-100*k-3, INK, 2.5, "11 8"); f.t(300, 62, "大橢圓：跨 100 列", "l", "strong", 0, 28); f.t(300, 106, "整個 warp 做到這裡才結束", "l", "", 1, 27); f.t(470, 318, "其他 31 條都在等", "c", "strong", 0, 28); f.t(380, 410, "一個 warp 的 32 條 thread（高度＝要做幾列 tile）", "c", "", 1, 26); return f
def rule():                                 # who does a splat: one thread, or the whole warp row by row
    f = Fig(760, 480); s = 40
    for p, (X, o, n) in enumerate(((30, O(170, 190, -.35, 22, 10, .6), 8), (410, O(530, 190, -1.15, 52, 13, .6), 8))):
        for y in range(n):
            c = o.cols(30+y*s, 30+y*s+s-1); f.r(X, 30+y*s, 280 if p == 0 else 240, s-3, SOFT)
            if c: x0, x1 = (c[0]-X)//s*s+X, (c[1]-X)//s*s+X+s; f.r(x0, 30+y*s, x1-x0-2, s-3, BLUE if p == 0 else W4[y%4], 'fill-opacity=".6"')
            if p: f.t(662, 32+y*s, f"thread {y}", "l", "", 1, 23)
        f.g += f'<path d="{o.path()}" fill="none" stroke="{INK}" stroke-width="4"/>'
    f.t(170, 366, "小橢圓：4 列以內", "c", "strong", 0, 29); f.t(170, 410, "一條 thread 做完整個", "c", "", 0, 27); f.t(560, 366, "大橢圓：超過 4 列", "c", "strong", 0, 29); f.t(560, 410, "32 條一起做，每條一列", "c", "", 0, 27); return f
def twosteps():                             # a warp with 31 small splats and one tall one
    f = Fig(1664, 540)
    for p, (y, n, d) in enumerate(((0, "第 1 步：各做各的小橢圓", "拿到大橢圓的 thread 9 先跳過"), (250, "第 2 步：32 條一起做大橢圓", "每條一列，做完再換下 32 列"))):
        f.t(0, y, n, "l", "strong", 0, 30); f.t(420, y+3, d, "l", "", 1, 27)
        for i, v in enumerate(ROWS32):
            x = i*34
            for r in range(4):
                on = (r < v and v <= 4) if p == 0 else r*32+i < 100; f.r(x, y+54+r*34, 30, 30, (BLUE if p == 0 else ORANGE) if on else "#E3E8DA")
        f.t(0, y+196, "thread 0", "l", "", 1, 24); f.t(1084, y+196, "thread 31", "r", "", 1, 24)
    f.t(1150, 0, "這個 warp 的總工作", "l", "strong", 0, 30)
    for k, (n, v, c) in enumerate((("基本版", 100, GREY), ("我們", 8, BLUE))): f.t(1150, 78+k*130, n, "l", "", 0, 28); f.r(1150, 122+k*130, 4*v, 44, c, rx=4); f.t(1150+4*v+14, 126+k*130, f"{v} 列", "l", "strong", 0, 28)
    f.t(1150, 346, "一格＝處理一列 tile", "l", "", 1, 27); f.t(1150, 390, "大橢圓 100 列 ÷ 32 條 → 4 輪", "l", "", 1, 27); f.t(1150, 434, "小橢圓最多 4 列，合計 8 列", "l", "", 1, 27); return f
def stripes(branch):                        # lanes of a warp with and without a branch
    f = Fig(470, 200)
    for i in range(16):
        for seg in range(2 if branch else 1): f.r(seg*236, i*12, 228, 10, BLUE if not branch or (i*7 % 3 != 0) == (seg == 0) else "#DFE4D6")
    return f
def share():                                # work spread over threads, as an idea
    f = Fig(400, 260)
    for i, v in enumerate((20, 34, 190, 26, 16)): f.r(10+i*30, 230-v, 24, v, ORANGE if v > 100 else BLUE)
    f.a(176, 130, 220, 130)
    for i, v in enumerate((20, 34, 0, 26, 16)): f.r(238+i*30, 230-v, 24, v, BLUE); f.r(238+i*30, 230-v-40, 24, 38, ORANGE)
    return f
def memory():
    f = Fig(400, 260)
    for k in range(24): f.r(10+k*16, 30, 13, 70, BLUE if k in (1, 4, 9, 13, 18, 22) else "#D3DAC6"); f.r(10+k*16, 170, 13, 70, BLUE if 5 <= k < 11 else "#D3DAC6")
    f.a(200, 112, 200, 158); return f
