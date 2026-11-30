"""Generator for the CreditCast README banner (docs/images/creditcast-banner.png).

Writes ``banner_<option>.html`` next to this script: an inline-SVG drawing plus the wordmark,
in the same layout as the VolFore, PairTrade, CurveCast and FoliOpt banners. Options:

  a  distance to default: asset-value paths drifting above a default barrier
  b  the Baa credit spread since 1986 with recessions shaded
  c  a credit-cycle clock: repair, expansion, late cycle, stress
  d  a cloud of firms ranked by distance to default, a few slipping under the barrier
  e  equity as a call option on the firm's assets (Merton's hockey stick)

Render at 2x with Playwright (Node), for example::

    python docs/brand/make_banner.py b
    node -e "const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();\
const p=await b.newPage({viewport:{width:1600,height:480},deviceScaleFactor:2});\
await p.goto('file://'+require('path').resolve('docs/brand/banner_b.html'));await p.waitForTimeout(500);\
await p.screenshot({path:'docs/images/creditcast-banner.png'});await b.close()})()"
"""
import math
import random
import sys
from pathlib import Path

W, H = 1600, 480
X0, X1, YB, YT = 110, 650, 390, 90
A, B, BG, GRID = "#fbbf24", "#fb7185", "#0b1220", "#2a3550"
MUTED, BAR = "#61708f", "#4a6496"

# Moody's Baa minus 10y Treasury, month-end, Jan 1986 to Nov 2026 (FRED BAA10Y); recessions from USREC.
BAA = Path(__file__).with_name("baa_monthly.txt")
REC = [(54, 62), (182, 190), (263, 281), (409, 411)]


def poly(pts, stroke, w=4.5, extra=""):
    p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{w}" '
            f'stroke-linecap="round" stroke-linejoin="round" {extra}/>')


def dot(x, y, c, r=6.5):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{BG}" stroke="{c}" stroke-width="3"/>'


def label(x, y, text, c=MUTED, size=15, anchor="middle"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{c}" font-size="{size}" text-anchor="{anchor}" '
            f'font-family="JetBrains Mono">{text}</text>')


GRAD = (f'<defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="{A}"/>'
        f'<stop offset="1" stop-color="{B}"/></linearGradient>'
        f'<linearGradient id="gv" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="{A}"/>'
        f'<stop offset="1" stop-color="{B}"/></linearGradient></defs>')


def option_a():
    """Asset-value paths over a default barrier, with the horizon distribution and its default tail."""
    rng = random.Random(7)
    barrier, start, xs, xe = 300, 190, X0, 560
    n = 120
    svg = [f'<line x1="{xs}" y1="{barrier}" x2="{X1 + 10}" y2="{barrier}" stroke="{B}" stroke-width="2.2" stroke-dasharray="8 7"/>',
           label(xs, barrier + 30, "default barrier = debt", B, 15, "start")]
    ends = []
    for _k in range(9):
        y, pts = start, []
        for i in range(n + 1):
            pts.append((xs + (xe - xs) * i / n, y))
            y += rng.gauss(0.28, 6.4)
        ends.append(pts[-1][1])
        hit = any(p[1] > barrier for p in pts)
        svg.append(poly(pts, B if hit else BAR, 1.8, f'opacity="{0.9 if hit else 0.55}"'))
    mean = [(xs + (xe - xs) * i / n, start + 0.28 * i) for i in range(n + 1)]
    svg.append(poly(mean, "url(#g)", 5))
    svg.append(dot(xs, start, A, 8))
    # horizon density, drawn sideways
    mu, sd, cx = start + 34, 58, xe + 12
    dens = [(cx + 85 * math.exp(-0.5 * ((y - mu) / sd) ** 2), y) for y in range(100, 400, 3)]
    svg.append(poly(dens, A, 2.4, 'opacity="0.9"'))
    tail = [(cx, barrier)] + [(x, y) for x, y in dens if y >= barrier] + [(cx, dens[-1][1])]
    svg.append('<polygon points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in tail) + f'" fill="{B}" opacity="0.45"/>')
    svg.append(f'<line x1="{cx}" y1="100" x2="{cx}" y2="400" stroke="{GRID}" stroke-width="1.5"/>')
    # distance-to-default arrow
    ax = cx - 26
    svg.append(f'<line x1="{ax}" y1="{mu + 6}" x2="{ax}" y2="{barrier - 6}" stroke="#e8eefc" stroke-width="2"/>'
               f'<path d="M{ax - 6},{mu + 14} L{ax},{mu + 4} L{ax + 6},{mu + 14}" fill="none" stroke="#e8eefc" stroke-width="2"/>'
               f'<path d="M{ax - 6},{barrier - 14} L{ax},{barrier - 4} L{ax + 6},{barrier - 14}" fill="none" stroke="#e8eefc" stroke-width="2"/>')
    svg.append(label(ax - 12, (mu + barrier) / 2 + 5, "DD", "#e8eefc", 17, "end"))
    return svg


def option_b():
    """The real Baa spread since 1986, recessions shaded."""
    v = [float(t) for t in BAA.read_text().split()]
    n = len(v)
    sx = lambda i: X0 + (X1 - X0) * i / (n - 1)
    sy = lambda y: YB - (y - 1.0) / (6.3 - 1.0) * (YB - YT)
    svg = []
    for a, b in REC:
        svg.append(f'<rect x="{sx(a):.1f}" y="{YT - 10}" width="{sx(b) - sx(a):.1f}" height="{YB - YT + 10}" fill="{B}" opacity="0.13"/>')
    area = [(sx(i), sy(y)) for i, y in enumerate(v)]
    svg.append('<polygon points="' + f"{sx(0):.1f},{YB} " + " ".join(f"{x:.1f},{y:.1f}" for x, y in area)
               + f' {sx(n - 1):.1f},{YB}" fill="url(#gv)" opacity="0.10"/>')
    svg.append(poly(area, "url(#g)", 3.4))
    svg.append(f'<line x1="{X0}" y1="{YB + 18}" x2="{X1}" y2="{YB + 18}" stroke="{GRID}" stroke-width="1.5"/>')
    for yr in (1990, 2000, 2010, 2020):
        i = (yr - 1986) * 12
        svg.append(f'<line x1="{sx(i):.1f}" y1="{YB + 12}" x2="{sx(i):.1f}" y2="{YB + 24}" stroke="{GRID}" stroke-width="1.5"/>'
                   + label(sx(i), YB + 46, str(yr)))
    peak = max(range(n), key=lambda i: v[i])
    svg.append(dot(sx(peak), sy(v[peak]), B, 7))
    svg.append(label(sx(peak) + 16, sy(v[peak]) + 6, "2008", B, 15, "start"))
    svg.append(dot(sx(n - 1), sy(v[-1]), A, 7))
    return svg


def option_c():
    """A credit-cycle clock with a needle pointing at today's phase."""
    cx, cy, r = 380, 245, 150
    phases = [("repair", A, 135, 225), ("expansion", "#facc15", 225, 315), ("late cycle", "#fb923c", 315, 405), ("stress", B, 45, 135)]
    svg = []
    for name, c, a0, a1 in phases:
        p0 = (cx + r * math.cos(math.radians(a0)), cy + r * math.sin(math.radians(a0)))
        p1 = (cx + r * math.cos(math.radians(a1 - 4)), cy + r * math.sin(math.radians(a1 - 4)))
        svg.append(f'<path d="M{p0[0]:.1f},{p0[1]:.1f} A{r},{r} 0 0 1 {p1[0]:.1f},{p1[1]:.1f}" fill="none" '
                   f'stroke="{c}" stroke-width="16" stroke-linecap="round" opacity="0.9"/>')
        mid = math.radians((a0 + a1) / 2)
        lx, ly = cx + (r + 78) * math.cos(mid), cy + (r + 40) * math.sin(mid)
        svg.append(label(lx, ly + 5, name, c, 16))
    for k in range(48):
        a = math.radians(k * 7.5)
        svg.append(f'<line x1="{cx + (r - 30) * math.cos(a):.1f}" y1="{cy + (r - 30) * math.sin(a):.1f}" '
                   f'x2="{cx + (r - 22 - 6 * (k % 6 == 0)) * math.cos(a):.1f}" y2="{cy + (r - 22 - 6 * (k % 6 == 0)) * math.sin(a):.1f}" '
                   f'stroke="{GRID}" stroke-width="2"/>')
    na = math.radians(338)
    svg.append(f'<line x1="{cx}" y1="{cy}" x2="{cx + (r - 40) * math.cos(na):.1f}" y2="{cy + (r - 40) * math.sin(na):.1f}" '
               f'stroke="url(#g)" stroke-width="6" stroke-linecap="round"/>')
    svg.append(f'<circle cx="{cx}" cy="{cy}" r="13" fill="{BG}" stroke="{A}" stroke-width="4"/>')
    return svg


def option_d():
    """Firms as dots by distance to default; the weakest few cross the barrier."""
    rng = random.Random(11)
    barrier = 345
    svg = [f'<line x1="{X0}" y1="{barrier}" x2="{X1}" y2="{barrier}" stroke="{B}" stroke-width="2.2" stroke-dasharray="8 7"/>',
           label(X1, barrier + 30, "DD = 0", B, 15, "end")]
    pts = []
    for _ in range(170):
        x = rng.uniform(X0 + 10, X1 - 10)
        dd = abs(rng.gauss(0, 1)) ** 0.8
        y = barrier - 18 - dd * 120 - rng.uniform(0, 40)
        pts.append((x, max(y, YT)))
    for x, y in sorted(pts, key=lambda p: -p[1]):
        t = (barrier - y) / (barrier - YT)
        c = A if t > 0.45 else ("#fb923c" if t > 0.18 else B)
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{3 + 3 * (1 - t):.1f}" fill="{c}" opacity="{0.35 + 0.5 * (1 - t):.2f}"/>')
    for x in (230, 415, 560):
        y0, y1 = barrier - 45, barrier + 22
        svg.append(f'<line x1="{x}" y1="{y0}" x2="{x}" y2="{y1 - 10}" stroke="{B}" stroke-width="1.6" stroke-dasharray="3 4"/>')
        svg.append(dot(x, y1, B, 6))
    return svg


def option_e():
    """Equity = call on firm assets with strike = face value of debt."""
    F = 330
    sx = lambda v: X0 + (X1 - X0) * v / 800
    sy = lambda e: YB - (YB - YT) * e / 470
    svg = [f'<line x1="{X0}" y1="{YB}" x2="{X1}" y2="{YB}" stroke="{GRID}" stroke-width="1.5"/>',
           f'<line x1="{X0}" y1="{YB}" x2="{X0}" y2="{YT}" stroke="{GRID}" stroke-width="1.5"/>',
           label(X1, YB + 34, "firm assets", MUTED, 15, "end"), label(X0 + 10, YT - 8, "equity", MUTED, 15, "start")]
    svg.append(poly([(sx(0), sy(0)), (sx(F), sy(0)), (sx(800), sy(800 - F))], BAR, 2.4, 'stroke-dasharray="6 6"'))
    sig, T = 0.35, 1.0
    curve = []
    for i in range(1, 161):
        v = 5 * i
        d1 = (math.log(v / F) + 0.5 * sig ** 2 * T) / (sig * math.sqrt(T))
        d2 = d1 - sig * math.sqrt(T)
        nd = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
        curve.append((sx(v), sy(v * nd(d1) - F * nd(d2))))
    svg.append(poly(curve, "url(#g)", 5))
    svg.append(f'<line x1="{sx(F):.1f}" y1="{YB + 6}" x2="{sx(F):.1f}" y2="{YT + 40}" stroke="{B}" stroke-width="2" stroke-dasharray="4 6"/>')
    svg.append(label(sx(F), YB + 34, "debt", B, 15))
    # asset distribution along the x axis, its left tail below the strike shaded
    m, s = 520, 120
    dens = [(sx(v), YB - 70 * math.exp(-0.5 * ((v - m) / s) ** 2)) for v in range(150, 800, 5)]
    svg.append(poly(dens, A, 2, 'opacity="0.7"'))
    tail = [(sx(150), YB)] + [(x, y) for x, y in dens if x <= sx(F)] + [(sx(F), YB)]
    svg.append('<polygon points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in tail) + f'" fill="{B}" opacity="0.4"/>')
    v0 = 520
    d1 = (math.log(v0 / F) + 0.5 * sig ** 2) / sig
    nd = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    svg.append(dot(sx(v0), sy(v0 * nd(d1) - F * nd(d1 - sig)), A, 8))
    return svg


def html(svg) -> str:
    return f'''<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:{BG}}}
.wrap{{width:{W}px;height:{H}px;position:relative;overflow:hidden;background:radial-gradient(900px 420px at 26% 45%,#2a1d2e 0%,{BG} 65%);font-family:"Inter Display","Inter",sans-serif}}
svg{{position:absolute;left:0;top:0}}
.word{{position:absolute;left:720px;top:150px;color:#e8eefc;font-size:136px;letter-spacing:-4px;line-height:1}}
.a{{font-weight:300}} .b{{font-weight:700;background:linear-gradient(90deg,{A},{B});-webkit-background-clip:text;background-clip:text;color:transparent}}
.rule{{position:absolute;left:728px;top:298px;width:120px;height:3px;background:{A};border-radius:2px}}
.tag{{position:absolute;left:728px;top:318px;color:#8fa3c8;font:500 24px "JetBrains Mono",monospace}}
</style></head><body><div class="wrap"><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">{GRAD}
{"".join(svg)}</svg>
<div class="word"><span class="a">Credit</span><span class="b">Cast</span></div><div class="rule"></div>
<div class="tag">Credit cycle and high-yield forecasting</div></div></body></html>'''


if __name__ == "__main__":
    opts = {"a": option_a, "b": option_b, "c": option_c, "d": option_d, "e": option_e}
    for o in (sys.argv[1:] or list(opts)):
        Path(__file__).with_name(f"banner_{o}.html").write_text(html(opts[o]()))
