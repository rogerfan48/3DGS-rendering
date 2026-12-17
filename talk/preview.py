#!/usr/bin/env python3
"""Pictures of the slides or of the page, to check the layout without a browser window.

usage: talk/preview.py slides [id...]     -> build/preview/<id>.png, and any text that leaves its box
       talk/preview.py page [width] [light|dark]  -> build/preview/page.png
Needs talk/setup_browser.sh once. Run it with third_party/venv/bin/python.
"""
import json, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "build/preview"; OUT.mkdir(parents=True, exist_ok=True)
B = ROOT / "third_party/browser"; libs = sorted({str(p.parent) for p in B.glob("root/**/*.so*")})
if libs and "PREVIEW" not in os.environ:       # the browser's libraries must be known before the process starts
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PREVIEW": "1", "LD_LIBRARY_PATH": ":".join(libs), "PLAYWRIGHT_BROWSERS_PATH": str(B)})
from playwright.sync_api import sync_playwright

# What claude.ai/Slides applies before the deck's own stylesheet.
BASE = """*{margin:0}body{font:32px/1.2 sans-serif}body>section{width:1920px!important;height:1080px!important;overflow:hidden!important;box-sizing:border-box!important;position:relative;isolation:isolate}
aside{display:none}h1{font-size:96px;font-weight:600}h2{font-size:64px;font-weight:600}h3{font-size:44px;font-weight:600}p,li,h1,h2,h3,td,th{overflow-wrap:break-word}
table{width:100%;border-collapse:separate;border-spacing:0;border:solid #0003;border-width:2px 0 0 2px}th,td{padding:.35em .6em;text-align:left;border:solid #0003;border-width:0 2px 2px 0}"""
OVERFLOW = """[...document.querySelectorAll('section')].flatMap(s=>{const o=s.getBoundingClientRect();return [...s.querySelectorAll('p,h1,h2,h3,table,ul,ol')].filter(e=>{const r=e.getBoundingClientRect();
return r.bottom-o.top>1010||r.right>1860||e.scrollWidth>e.clientWidth+2}).map(e=>s.id+': '+e.textContent.trim().slice(0,40))})"""

with sync_playwright() as p:
    browser = p.chromium.launch()
    if sys.argv[1] == "slides":
        deck = ROOT / "talk/slides/project"; index = json.load(open(deck / "deck.json")); assets = json.load(open(ROOT / "talk/slides/assets.json"))
        ids = sys.argv[2:] or index["order"]
        html = "".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in index["faces"].values()) + f"<style>{BASE}{(deck / 'deck.css').read_text()}</style>"
        html += "".join((deck / f"slides/{i}.html").read_text() for i in ids)
        html = re.sub(r'src="/_blob/(\w+)"', lambda m: f'src="file://{ROOT}/talk/page/img/{assets[m[1]]}"', html)
        (OUT / "slides.html").write_text(html)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}); page.goto(f"file://{OUT}/slides.html"); page.wait_for_timeout(2500)
        for i in ids: page.locator(f"#{i}").screenshot(path=OUT / f"{i}.png")
        print(len(ids), "slides in", OUT, "| text outside its box:", page.evaluate(OVERFLOW) or "none")
    else:
        width, theme = int((sys.argv + [1200] * 3)[2]), (sys.argv + ["light"] * 4)[3]
        page = browser.new_page(viewport={"width": width, "height": 1000}, color_scheme=theme)
        page.on("pageerror", lambda e: print("error:", e)); page.goto(f"file://{ROOT}/talk/page/index.html"); page.wait_for_timeout(1500)
        page.screenshot(path=OUT / "page.png", full_page=True); print(OUT / "page.png", "| width of the content:", page.evaluate("document.documentElement.scrollWidth"))
