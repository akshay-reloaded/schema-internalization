"""Draw the validation-loss curve as a dependency-free SVG.

Reads the training log rather than a hand-copied table, so the figure cannot
drift from the run it describes. Writes paper/figures/val_loss.svg.

The y-axis is logarithmic and non-negotiable: validation loss spans 1.621 to
0.002, roughly three orders of magnitude. On a linear axis every point after the
first would be pinned to the baseline and the flattening -- which is the whole
argument of §6.7 -- would be invisible.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Pinned to the round-1 run. results/log_train.txt is overwritten by every
# later local attempt, and by 2026-11-08 held a round-3 run that never got past
# its first evaluation -- re-running this script against it would silently
# redraw Figure 1 from the wrong training run.
LOG = ROOT / "results" / "log_train.20260831-120752.txt"
OUT = ROOT / "paper" / "figures" / "val_loss.svg"

FLAT_FROM = 1600          # where the curve stops improving; annotated in the figure
W, H = 760, 380
L, R, T, B = 66, 26, 46, 52   # margins


def read_curve(path: Path) -> list[tuple[int, float]]:
    text = path.read_text(errors="replace").replace("\r", "\n")
    pts = [(int(i), float(v)) for i, v in
           re.findall(r"Iter (\d+): Val loss ([0-9.]+)", text)]
    if not pts:
        raise SystemExit(f"no validation losses found in {path}")
    return pts


def main() -> None:
    pts = read_curve(LOG)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_max = max(xs)
    # Log decades spanning the data, snapped outward to clean powers of ten.
    lo = 10 ** math.floor(math.log10(min(ys)))
    hi = 10 ** math.ceil(math.log10(max(ys)))

    def px(x: float) -> float:
        return L + (x / x_max) * (W - L - R)

    def py(y: float) -> float:
        f = (math.log10(y) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        return H - B - f * (H - T - B)

    decades = []
    d = lo
    while d <= hi * 1.0001:
        decades.append(d)
        d *= 10

    def fmt(v: float) -> str:
        return f"{v:g}" if v >= 1 else f"{v:.3f}".rstrip("0").rstrip(".")

    o = []
    a = o.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
      f'width="{W}" height="{H}" font-family="-apple-system,BlinkMacSystemFont,'
      f'\'Segoe UI\',Helvetica,Arial,sans-serif" role="img" '
      f'aria-label="Validation loss against training iteration, logarithmic scale. '
      f'Falls from 1.621 at iteration 1 to 0.007 by iteration {FLAT_FROM}, then stays '
      f'between 0.002 and 0.009 for the remaining iterations.">')
    # Both themes declared; the media query covers a dark viewer (GitHub included).
    a("<style>"
      ".surface{fill:#fcfcfb}.ink{fill:#0b0b0b}.ink2{fill:#52514e}"
      ".grid{stroke:#e6e5e1}.axis{stroke:#c9c8c3}.series{stroke:#2a78d6}"
      ".dot{fill:#2a78d6}.ring{stroke:#fcfcfb}.flat{fill:#0b0b0b;fill-opacity:.045}"
      "@media(prefers-color-scheme:dark){"
      ".surface{fill:#1a1a19}.ink{fill:#ffffff}.ink2{fill:#c3c2b7}"
      ".grid{stroke:#2f2f2d}.axis{stroke:#4a4a47}.series{stroke:#3987e5}"
      ".dot{fill:#3987e5}.ring{stroke:#1a1a19}.flat{fill:#ffffff;fill-opacity:.07}}"
      "</style>")
    a(f'<rect class="surface" width="{W}" height="{H}"/>')

    a(f'<text class="ink" x="{L}" y="22" font-size="14" font-weight="600">'
      f'Validation loss by training iteration</text>')
    a(f'<text class="ink2" x="{L}" y="38" font-size="11.5">'
      f'Log scale. One epoch, 4,428 iterations.</text>')

    # Flat region: the claim the figure exists to support.
    a(f'<rect class="flat" x="{px(FLAT_FROM):.1f}" y="{T}" '
      f'width="{px(x_max)-px(FLAT_FROM):.1f}" height="{H-B-T}"/>')

    for dv in decades:                                     # y grid + ticks
        y = py(dv)
        a(f'<line class="grid" x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" stroke-width="1"/>')
        a(f'<text class="ink2" x="{L-9}" y="{y+3.5:.1f}" font-size="11" '
          f'text-anchor="end">{fmt(dv)}</text>')

    for xv in range(0, x_max + 1, 1000):                   # x ticks
        a(f'<line class="axis" x1="{px(xv):.1f}" y1="{H-B}" x2="{px(xv):.1f}" '
          f'y2="{H-B+4}" stroke-width="1"/>')
        a(f'<text class="ink2" x="{px(xv):.1f}" y="{H-B+18}" font-size="11" '
          f'text-anchor="middle">{xv:,}</text>')
    a(f'<line class="axis" x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke-width="1"/>')

    a(f'<text class="ink2" x="{(L+W-R)/2:.0f}" y="{H-8}" font-size="11.5" '
      f'text-anchor="middle">training iteration</text>')
    a(f'<text class="ink2" x="14" y="{(T+H-B)/2:.0f}" font-size="11.5" '
      f'text-anchor="middle" transform="rotate(-90 14 {(T+H-B)/2:.0f})">'
      f'validation loss</text>')

    a(f'<text class="ink2" x="{px(FLAT_FROM)+8:.1f}" y="{T+14}" font-size="11">'
      f'flat from ~{FLAT_FROM:,} &#8212; 2,828 further iterations, no gain</text>')

    d = " ".join(("M" if i == 0 else "L") + f"{px(x):.1f} {py(y):.1f}"
                 for i, (x, y) in enumerate(pts))
    a(f'<path class="series" d="{d}" fill="none" stroke-width="2" '
      f'stroke-linejoin="round" stroke-linecap="round"/>')
    # Skip a marker that would collide with the one before it -- the final
    # eval sits 28 iterations after the previous one, which is sub-pixel at this
    # width, and two overlapping dots read as a smudge rather than as two points.
    last_drawn = None
    for x, y in pts:
        cx, cy = px(x), py(y)
        if last_drawn is not None and math.hypot(cx - last_drawn[0], cy - last_drawn[1]) < 10:
            continue
        a(f'<circle class="ring" cx="{cx:.1f}" cy="{cy:.1f}" r="4" '
          f'fill="none" stroke-width="2"/>')
        a(f'<circle class="dot" cx="{cx:.1f}" cy="{cy:.1f}" r="4"/>')
        last_drawn = (cx, cy)

    # Sparing direct labels: start, the elbow, and the end.
    for x, y, dx, dy, anc in ((xs[0], ys[0], 10, 4, "start"),
                              (FLAT_FROM, dict(pts)[FLAT_FROM], 0, -12, "middle"),
                              (xs[-1], ys[-1], -4, -12, "end")):
        a(f'<text class="ink" x="{px(x)+dx:.1f}" y="{py(y)+dy:.1f}" font-size="11.5" '
          f'font-weight="600" text-anchor="{anc}">{y:g}</text>')

    a("</svg>")
    OUT.write_text("\n".join(o))
    print(f"[write] {OUT}  ({len(pts)} points, {min(ys)}–{max(ys)})")


if __name__ == "__main__":
    main()
