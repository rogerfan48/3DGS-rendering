# Slides and explanation

| | Live version | Copy in this folder |
| --- | --- | --- |
| Slides (31, Chinese) | <https://claude.ai/artifact/MxWgrv2gTcDd576YFKSxFV> | `slides/project/`, one HTML file per slide, order in `deck.json` |
| Illustrated explanation (Chinese) | <https://claude.ai/artifact/HP3P2pBhCoits616g57CdF> | `page/index.html` |

The live versions open only for people they are shared with. The slides are edited in the browser, so the live version is the current one and the copy
(2026-12-17) can be older.

```sh
python3 talk/page/build.py                                   # page/index.html from template.html, figures.py, results/ and src/
tools/setup_references.sh && talk/setup_browser.sh           # once, for the previews
third_party/venv/bin/python talk/preview.py slides           # pictures of all slides in build/preview/
third_party/venv/bin/python talk/preview.py page 390 dark    # the page as a phone shows it
```

Pictures in `page/img/` are rendered from real scenes:

```sh
make build/media && mkdir -p build/page
tools/gpu.sh build/media .                                                        # renders, heat maps, memory order, fly-through
for r in flashgs gsplat; do LD_LIBRARY_PATH= tools/gpu.sh third_party/venv/bin/python tools/analysis/quality.py $r; done
tools/gpu.sh build/splat --view 0 --ref data/refs --out build/page data/scenes/bicycle
third_party/venv/bin/python talk/page/pics.py
```

`slides/assets.json` maps the picture ids used by the slides to the files in `page/img/`.
