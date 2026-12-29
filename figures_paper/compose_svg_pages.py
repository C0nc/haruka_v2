#!/usr/bin/env python3
"""Assemble the paper figure pages (vector SVG + PNG preview) from the per-panel files.

Which panel goes where, and its letter, comes from paper_panels.py (rows and letters of Haruka_Fig1-6.pdf).

Layout rules (all pages):
  - every panel is placed at the size it was drawn (no stretching), so fonts are the same size across a page;
  - each panel goes in as a plain <g transform> with a clip box (no nested <svg>, which Illustrator and some
    viewers do not scale/crop correctly, so panels ended up on top of each other);
  - the panel's own bold letter is removed and redrawn in a margin to the left of the panel, so it never
    sits on a title; generous gaps between panels and rows;
  - rows wider than MAXW wrap.
Output: figures_paper/paper_pages/<FigN>_<name>.svg and .png, numbered as in the paper:
  1 benchmark, 2 AD plaque (+ one Extended Data page), 3 exercise, 4 PEtracer, 5 lung fibrosis, 6 KRAS inhibitor.
    python compose_svg_pages.py            # all figures
    python compose_svg_pages.py fig5 fig6  # some figures
"""
import re, sys
from pathlib import Path
import numpy as np

FP = Path(__file__).resolve().parent
OUT = FP / 'paper_pages'
GAP_X = 16.0       # pt between panels in a row
GAP_Y = 18.0       # pt between rows
LW = 11.0          # pt margin left of each panel that holds its letter
MARGIN = 12.0      # pt around the page
MAXW = 740.0       # pt (261 mm); wider rows wrap
_HEAD = re.compile(r'<svg\b[^>]*>', re.S)
_LETTER = re.compile(r'<text style="font-weight: 700; font-size: 8px;[^>]*>([a-z]{1,2})</text>')   # ps.panel_label
LETTER_STYLE = "font-weight: 700; font-size: 8px; font-family: 'Arial', 'Helvetica', 'DejaVu Sans', sans-serif; fill: #2e2b28"


def read_panel(path, k):
    """(width, height, inner markup with ids prefixed, panel's own letter) of a matplotlib SVG, in pt."""
    s = Path(path).read_text()
    head = _HEAD.search(s); vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', head.group(0)).group(1).split()]
    body = s[head.end():s.rindex('</svg>')]
    body = re.sub(r'<metadata>.*?</metadata>', '', body, flags=re.S)
    m = _LETTER.search(body); own = m.group(1) if m else ''
    body = _LETTER.sub('', body, count=1)   # a second lettered axis (e.g. Fig. 2u,v) keeps its letter in place
    p = f'p{k}_'
    body = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{p}{m.group(1)}"', body)
    body = re.sub(r'url\(#([^)]+)\)', lambda m: f'url(#{p}{m.group(1)})', body)
    body = re.sub(r'(xlink:href|href)="#([^"]+)"', lambda m: f'{m.group(1)}="#{p}{m.group(2)}"', body)
    return vb[2], vb[3], body, own


def P(path, letter=None, crop=None):
    """A panel spec. letter: None = the panel's own letter, '' = no letter; crop = (y0, y1) height fractions."""
    return dict(path=Path(path), letter=letter, crop=crop)


def compose(rows, out, grid=0, justify=False):
    """rows: list of rows, each a list of P(...) or paths. Writes one SVG page.
    grid = n: the first n rows share column positions (column j starts at the same x in each), so panels line up.
    justify: spread the panels of every row so all rows start and end at the same x (no rescaling)."""
    items, k = [], 0
    for ri, r in enumerate(rows):
        line = []
        for spec in r:
            spec = spec if isinstance(spec, dict) else P(spec)
            w, h, body, own = read_panel(spec['path'], k); k += 1
            y0, y1 = spec['crop'] or (0.0, 1.0)
            line.append(dict(w=w, h=h * (y1 - y0), oy=h * y0, body=body, k=k, path=spec['path'], crop=(y0, y1), own=own,
                             letter=own if spec['letter'] is None else spec['letter']))
        if ri < grid: items.append(line); continue
        wrapped, cur, cw = [], [], 0.0                       # wrap rows wider than MAXW
        for p in line:
            pw = LW + p['w']
            if cur and cw + GAP_X + pw > MAXW: wrapped.append(cur); cur, cw = [], 0.0
            cw += (GAP_X if cur else 0) + pw; cur.append(p)
        wrapped.append(cur); items += wrapped
    ncol = max((len(r) for r in items[:grid]), default=0)
    colw = [max(r[j]['w'] for r in items[:grid] if len(r) > j) for j in range(ncol)]
    natural = [sum(LW + p['w'] for p in r) + GAP_X * (len(r) - 1) for r in items]
    Wj = max(natural)
    parts, y, W = [], MARGIN, 0.0
    for ri, r in enumerate(items):
        x = MARGIN
        gap = GAP_X + ((Wj - natural[ri]) / (len(r) - 1) if justify and len(r) > 1 else 0)
        for j, p in enumerate(r):
            p['x'], p['y'] = x + LW, y
            if p['letter']:
                parts.append(f'<text style="{LETTER_STYLE}" x="{x:.2f}" y="{y + 8:.2f}">{p["letter"]}</text>')
            px = x + LW; c = f'clip{p["k"]}'
            parts.append(f'<clipPath id="{c}"><rect x="0" y="{p["oy"]:.3f}" width="{p["w"]:.3f}" height="{p["h"]:.3f}"/></clipPath>')
            parts.append(f'<g transform="translate({px:.3f} {y - p["oy"]:.3f})" clip-path="url(#{c})">{p["body"]}</g>')
            x = px + (colw[j] if ri < grid else p['w']) + (GAP_X if ri < grid else gap)
        W = max(W, x - (GAP_X if ri < grid else gap)); y += max(p['h'] for p in r) + GAP_Y
    W, H = W + MARGIN, y - GAP_Y + MARGIN
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" '
           f'width="{W:.2f}pt" height="{H:.2f}pt" viewBox="0 0 {W:.2f} {H:.2f}">',
           f'<rect width="{W:.2f}" height="{H:.2f}" fill="#ffffff"/>', *parts, '</svg>']
    OUT.mkdir(exist_ok=True); (OUT / out).write_text('\n'.join(svg))
    print('wrote', out, f'{W / 72 * 25.4:.0f} x {H / 72 * 25.4:.0f} mm')
    png_page([p for r in items for p in r], W, H, OUT / Path(out).with_suffix('.png').name)


def png_page(panels, W, H, out, dpi=200):
    """PNG preview of a page: the panels' own PNG renders pasted at the positions of the SVG page."""
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import font_manager
    Image.MAX_IMAGE_PIXELS = None
    k = dpi / 72; page = Image.new('RGB', (round(W * k), round(H * k)), 'white'); draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family=['Arial', 'Helvetica', 'DejaVu Sans'], weight='bold')), round(8 * k))
    for p in panels:
        im = Image.open(p['path'].with_suffix('.png')).convert('RGB'); y0, y1 = p['crop']
        im = im.crop((0, round(im.height * y0), im.width, round(im.height * y1))).resize((round(p['w'] * k), round(p['h'] * k)), Image.LANCZOS)
        page.paste(im, (round(p['x'] * k), round(p['y'] * k)))
        if p['letter'] and not p['own']:   # panels drawn without a letter of their own get it in the margin, as in the SVG
            draw.text((round((p['x'] - LW) * k), round(p['y'] * k)), p['letter'], fill='#2e2b28', font=font)
    page.save(out); print('wrote', out.name, page.size)


def page(name):
    """One paper page from its rows in paper_panels.FIGS."""
    from paper_panels import FIGS
    f = FIGS[name]; d = FP / f['dir']; T = {}
    if name.startswith('Fig2'):
        # the microglia marker UMAPs were drawn as one 2-row figure (STARmap top, CODEX bottom): split at the blank row
        import matplotlib.pyplot as plt
        im = plt.imread(d / 'fig3t_s_umap_markers.png'); blank = (im[..., :3].min(2) > 0.99).all(1)
        mid = im.shape[0] // 2; cand = np.where(blank[int(mid * 0.8):int(mid * 1.2)])[0]
        c = (int(mid * 0.8) + (cand[len(cand) // 2] if len(cand) else mid - int(mid * 0.8))) / im.shape[0]
        T = {'fig3t_starmap_s_umap_markers': (0.0, c), 'fig3t_codex_s_umap_markers': (c, 1.0)}
    rows = [[P(d / ('fig3t_s_umap_markers.svg' if s in T else f'{s}.svg'), letter=let[:1], crop=T.get(s)) for s, let, _ in r] for r in f['rows']]
    compose(rows, f'{name}.svg', justify=True)


ALL = dict(fig1=['Fig1_benchmark'], fig2=['Fig2_AD_plaque', 'Fig2_ED_AD_plaque'], fig3=['Fig3_exercise'], fig4=['Fig4_PEtracer'],
           fig5=['Fig5_lung_fibrosis'], fig6=['Fig6_KRAS_inhibitor'])
if __name__ == '__main__':
    sys.path.insert(0, str(FP))
    for k in sys.argv[1:] or ALL:
        for name in ALL[k]: page(name)
