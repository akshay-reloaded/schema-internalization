"""Draw competence against restraint over training, as an SVG.

The finding in section 6.7 is a *timing* result: the model learns to use the tool
long before it learns to withhold it. A table states that; a chart shows the two
curves pulling apart, which is the point.

Both series are percentages of the same test split (`test_iid`) on one 0-100
axis -- no second scale. Using one split isolates the timing effect from the
generalization effect measured in section 6.4.

Reads results/sweep.json plus the per-checkpoint summaries, so the figure cannot
drift from the runs. Writes paper/figures/restraint_timing.svg.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures" / "restraint_timing.svg"
LOSS_FLAT = 1600            # where Figure 1's curve goes flat

W, H = 760, 400
L, R, T, B = 52, 128, 58, 52


def load() -> list[tuple[int, float, float]]:
    rows = []
    for path in sorted((ROOT / "results").glob("summary_ft*.json")):
        tag = path.stem[len("summary_"):]
        it = 4428 if tag == "ft" else int(re.fullmatch(r"ft(\d+)", tag).group(1))
        for key, m in json.loads(path.read_text()).items():
            _, split, condition, _ = key.split("|")
            if split == "test_iid" and condition == "none":
                rows.append((it, m["exact_match"] * 100,
                             m["abstention_accuracy"] * 100))
    return sorted(rows)


def main() -> None:
    pts = load()
    if len(pts) < 2:
        raise SystemExit("need at least two evaluated checkpoints -- "
                         "run scripts/08_checkpoint_sweep.sh")
    x_lo, x_hi = 1000, 4600

    def px(x): return L + (x - x_lo) / (x_hi - x_lo) * (W - L - R)
    def py(v): return H - B - (v / 100) * (H - T - B)

    o = []; a = o.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
      f'height="{H}" font-family="-apple-system,BlinkMacSystemFont,\'Segoe UI\','
      f'Helvetica,Arial,sans-serif" role="img" aria-label="Two curves against '
      f'training iteration on test_iid. Exact match starts at 75.2 percent at '
      f'iteration 1500 and rises to 96.9. Abstention accuracy starts at 25.5 '
      f'percent, jumps to 98 by iteration 2000, and reaches 100. Validation loss '
      f'goes flat at iteration 1600, while abstention is still near 25 percent.">')
    a("<style>"
      ".surface{fill:#fcfcfb}.ink{fill:#0b0b0b}.ink2{fill:#52514e}"
      ".grid{stroke:#e6e5e1}.axis{stroke:#c9c8c3}"
      ".s1{stroke:#2a78d6}.d1{fill:#2a78d6}.s2{stroke:#eb6834}.d2{fill:#eb6834}"
      ".ring{stroke:#fcfcfb}.flat{fill:#0b0b0b;fill-opacity:.045}.flatline{stroke:#c9c8c3}"
      "@media(prefers-color-scheme:dark){"
      ".surface{fill:#1a1a19}.ink{fill:#ffffff}.ink2{fill:#c3c2b7}"
      ".grid{stroke:#2f2f2d}.axis{stroke:#4a4a47}"
      ".s1{stroke:#3987e5}.d1{fill:#3987e5}.s2{stroke:#d95926}.d2{fill:#d95926}"
      ".ring{stroke:#1a1a19}.flat{fill:#ffffff;fill-opacity:.07}.flatline{stroke:#4a4a47}}"
      "</style>")
    a(f'<rect class="surface" width="{W}" height="{H}"/>')
    a(f'<text class="ink" x="{L}" y="22" font-size="14" font-weight="600">'
      f'The model learns to use the tool before it learns to withhold it</text>')
    a(f'<text class="ink2" x="{L}" y="38" font-size="11.5">'
      f'test_iid, no schema in context. Both axes are percentages of the same 180 items.</text>')

    a(f'<rect class="flat" x="{px(LOSS_FLAT):.1f}" y="{T}" '
      f'width="{px(x_hi)-px(LOSS_FLAT):.1f}" height="{H-B-T}"/>')
    a(f'<line class="flatline" x1="{px(LOSS_FLAT):.1f}" y1="{T}" '
      f'x2="{px(LOSS_FLAT):.1f}" y2="{H-B}" stroke-width="1"/>')
    # Annotation sits low and to the right of the guide line. Both curves are
    # above 75 across that span, so nothing crosses it; the guide line itself
    # carries the reader from the text back to the iteration it marks.
    a(f'<text class="ink2" x="{px(LOSS_FLAT)+8:.1f}" y="{py(21):.1f}" font-size="10.5">'
      f'validation loss is flat from here on (Figure 1) &#8212;</text>')
    a(f'<text class="ink2" x="{px(LOSS_FLAT)+8:.1f}" y="{py(21)+14:.1f}" font-size="10.5">'
      f'restraint is still near 25% and has all of its climb ahead of it</text>')
    a(f'<text class="ink2" x="{px(LOSS_FLAT)+8:.1f}" y="{py(21)+31:.1f}" font-size="10">'
      f'dashed: no checkpoint between 1,500 and 2,000 &#8212; endpoints measured, path assumed</text>')

    for v in range(0, 101, 25):
        a(f'<line class="grid" x1="{L}" y1="{py(v):.1f}" x2="{W-R}" y2="{py(v):.1f}" stroke-width="1"/>')
        a(f'<text class="ink2" x="{L-8}" y="{py(v)+3.5:.1f}" font-size="11" '
          f'text-anchor="end">{v}</text>')
    for xv in (1000, 2000, 3000, 4000):
        a(f'<text class="ink2" x="{px(xv):.1f}" y="{H-B+18}" font-size="11" '
          f'text-anchor="middle">{xv:,}</text>')
    a(f'<line class="axis" x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke-width="1"/>')
    a(f'<text class="ink2" x="{(L+W-R)/2:.0f}" y="{H-8}" font-size="11.5" '
      f'text-anchor="middle">training iteration</text>')

    series = (("s1", "d1", [p[1] for p in pts], "exact match (competence)"),
              ("s2", "d2", [p[2] for p in pts], "abstention (restraint)"))

    # The two curves converge near 100, so their end-label blocks would overlap.
    # Place each at its own y, then separate them symmetrically to a minimum gap.
    ends = sorted(((py(v[2][-1]), i) for i, v in enumerate(series)))
    GAP = 34
    if ends[1][0] - ends[0][0] < GAP:
        mid = (ends[0][0] + ends[1][0]) / 2
        ends = [(mid - GAP / 2, ends[0][1]), (mid + GAP / 2, ends[1][1])]
    label_y = {i: y for y, i in ends}

    for idx, (cls, dot, vals, label) in enumerate(series):
        # The first segment spans a 500-iteration gap with no checkpoint inside it,
        # and it is where restraint does almost all of its climbing. A solid line
        # would assert a linear ramp we cannot observe, so it is drawn dashed:
        # the endpoints are measured, the path between them is not.
        a(f'<path class="{cls}" d="M{px(pts[0][0]):.1f} {py(vals[0]):.1f} '
          f'L{px(pts[1][0]):.1f} {py(vals[1]):.1f}" fill="none" stroke-width="2" '
          f'stroke-dasharray="5 4" stroke-linecap="round"/>')
        d = " ".join(("M" if i == 0 else "L") + f"{px(pts[i+1][0]):.1f} {py(v):.1f}"
                     for i, v in enumerate(vals[1:]))
        a(f'<path class="{cls}" d="{d}" fill="none" stroke-width="2" '
          f'stroke-linejoin="round" stroke-linecap="round"/>')
        for i, v in enumerate(vals):
            a(f'<circle class="ring" cx="{px(pts[i][0]):.1f}" cy="{py(v):.1f}" r="4" '
              f'fill="none" stroke-width="2"/>')
            a(f'<circle class="{dot}" cx="{px(pts[i][0]):.1f}" cy="{py(v):.1f}" r="4"/>')
        # Direct label at the line end, plus the first value -- the two numbers
        # the reader needs to see the divergence.
        ly = label_y[idx]
        lx = px(pts[-1][0]) + 12
        # Leader from the final marker to its displaced label block.
        a(f'<line class="{cls}" x1="{px(pts[-1][0])+5:.1f}" y1="{py(vals[-1]):.1f}" '
          f'x2="{lx-3:.1f}" y2="{ly-4:.1f}" stroke-width="1" opacity="0.45"/>')
        a(f'<text class="ink" x="{lx:.1f}" y="{ly:.1f}" font-size="11.5" '
          f'font-weight="600">{vals[-1]:.1f}</text>')
        a(f'<text class="ink2" x="{lx:.1f}" y="{ly+13:.1f}" font-size="10.5">{label}</text>')
        a(f'<text class="ink" x="{px(pts[0][0])-8:.1f}" y="{py(vals[0])+4:.1f}" '
          f'font-size="11.5" font-weight="600" text-anchor="end">{vals[0]:.1f}</text>')

    OUT.write_text("\n".join(o) + "\n</svg>")
    print(f"[write] {OUT}  ({len(pts)} checkpoints: "
          f"{', '.join(str(p[0]) for p in pts)})")


if __name__ == "__main__":
    main()
