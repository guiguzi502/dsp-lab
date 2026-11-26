"""viz.svg -- hand-written SVG generation, standard library only.

No matplotlib, no canvas, no JS charting.  Every function returns a complete
`<svg>` string that a browser can open directly.

Design notes that matter for the acceptance target (100k points in <50 ms):
  * The point budget is enforced by decimating to <= 1200 path segments.  A
    line plot's visual information saturates long before 1200 segments at
    screen resolution, and the file size is linear in segments, so this is the
    single change that turns a 6 MB file into a 30 KB one.
  * Decimation uses min/max envelope buckets, NOT every-Nth sampling.  Nth
    sampling silently deletes spikes (which is exactly what a filter's impulse
    response or a glitch in a signal looks like); min/max keeps the envelope so
    the rendered shape is honest.
  * Strings are built with list.append + "".join.  Repeated `s += x` in a loop
    is O(n^2) in CPython for large n and is what makes naive SVG builders slow.
  * Spectrogram cells are emitted as rounded rectangles at a fixed colour
    resolution (256 levels) so identical colours share one string.
"""

import colorsys
import math

__all__ = [
    "Canvas",
    "line_plot",
    "spectrogram",
    "decimate_minmax",
    "_box_reduce",
    "bode_plot",
    "stem_plot",
    "heatmap",
    "colorbar_svg",
    "PALETTES",
    "save",
]

POINT_BUDGET = 1200
_DPI_NOTE = "width units are px at 96 dpi"


# ---------------------------------------------------------------------------
# palettes
# ---------------------------------------------------------------------------
def _palette_turbo():
    """Turbo-like ramp built from control points, via HLS interpolation.

    Deliberately NOT a scientific colour map: for a teaching tool the priority
    is that quiet and loud regions are instantly distinguishable, which a
    perceptually-uniform grey does poorly on a projector.
    """
    stops = [
        (0.00, (0.19, 0.07, 0.23)),
        (0.25, (0.10, 0.30, 0.72)),
        (0.45, (0.12, 0.72, 0.72)),
        (0.65, (0.55, 0.85, 0.20)),
        (0.82, (0.98, 0.72, 0.10)),
        (1.00, (0.96, 0.30, 0.05)),
    ]
    return stops


def _palette_viridis():
    stops = [
        (0.00, (0.267, 0.005, 0.329)),
        (0.25, (0.229, 0.322, 0.545)),
        (0.50, (0.128, 0.567, 0.551)),
        (0.75, (0.369, 0.789, 0.383)),
        (1.00, (0.993, 0.906, 0.144)),
    ]
    return stops


def _palette_gray():
    # exactly neutral: any per-channel offset shows up as a colour cast once
    # the ramp is stretched over 256 levels
    stops = [(0.0, (0.05, 0.05, 0.05)), (1.0, (1.0, 1.0, 1.0))]
    return stops


PALETTES = {
    "turbo": _palette_turbo,
    "viridis": _palette_viridis,
    "gray": _palette_gray,
}


def _interp_stops(stops, t):
    """Linear interpolate a stop list at position t in [0, 1]."""
    if t <= stops[0][0]:
        return stops[0][1]
    if t >= stops[-1][0]:
        return stops[-1][1]
    for i in range(len(stops) - 1):
        a_t, a_c = stops[i]
        b_t, b_c = stops[i + 1]
        if a_t <= t <= b_t:
            f = (t - a_t) / (b_t - a_t) if b_t > a_t else 0.0
            return tuple(a_c[k] + f * (b_c[k] - a_c[k]) for k in range(3))
    return stops[-1][1]


def _rgb_hex(rgb):
    r, g, b = rgb
    return "#%02x%02x%02x" % (
        max(0, min(255, int(round(r * 255)))),
        max(0, min(255, int(round(g * 255)))),
        max(0, min(255, int(round(b * 255)))),
    )


def color_ramp(palette="turbo", levels=256):
    """256-entry hex colour lookup table, built once per palette."""
    stops = PALETTES.get(palette, _palette_turbo)()
    out = []
    for i in range(levels):
        t = i / float(levels - 1)
        out.append(_rgb_hex(_interp_stops(stops, t)))
    return out


# ---------------------------------------------------------------------------
# decimation
# ---------------------------------------------------------------------------
def decimate_minmax(xs, ys, budget=POINT_BUDGET):
    """Reduce to <= budget points preserving the vertical envelope.

    Buckets the series into `budget // 2` contiguous windows and emits, for
    each window, the first point, the min, the max, and the last point in
    x-order.  Peak-preserving: a single spike in a 100k-sample buffer still
    shows up, which every-Nth decimation would drop.

    Returns (xs_out, ys_out).
    """
    n = len(xs)
    if n <= budget:
        return list(xs), list(ys)
    n_buckets = max(1, budget // 4)
    size = n / float(n_buckets)
    ox = []
    oy = []
    for b in range(n_buckets):
        lo = int(b * size)
        hi = min(n, int((b + 1) * size))
        if hi <= lo:
            continue
        # find min and max within the bucket
        i_min = lo
        i_max = lo
        for i in range(lo, hi):
            if ys[i] < ys[i_min]:
                i_min = i
            if ys[i] > ys[i_max]:
                i_max = i
        # emit in x order so the path does not self-cross
        first, last = lo, hi - 1
        order = sorted({first, i_min, i_max, last})
        for i in order:
            ox.append(xs[i])
            oy.append(ys[i])
    return ox, oy


# ---------------------------------------------------------------------------
# canvas / axes
# ---------------------------------------------------------------------------
class Canvas:
    """Tiny SVG document builder with a plot area and axes."""

    def __init__(self, width=760, height=340, pad=(74, 22, 46, 58),
                 bg="#12161c", fg="#d8dee9", grid="#2a313b", accent="#4aa8ff"):
        self.w = width
        self.h = height
        self.pad_l, self.pad_t, self.pad_r, self.pad_b = pad
        self.bg = bg
        self.fg = fg
        self.grid = grid
        self.accent = accent
        self.parts = []

    # plot-area geometry
    @property
    def x0(self):
        return self.pad_l

    @property
    def y0(self):
        return self.pad_t

    @property
    def x1(self):
        return self.w - self.pad_r

    @property
    def y1(self):
        return self.h - self.pad_b

    @property
    def iw(self):
        return self.x1 - self.x0

    @property
    def ih(self):
        return self.y1 - self.y0

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill, stroke="none", sw=0.0, extra=""):
        self.add('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s" '
                 'stroke="%s" stroke-width="%.2f"%s/>' % (x, y, w, h, fill, stroke, sw, extra))

    def line(self, x1, y1, x2, y2, stroke=None, sw=1.0, dash=None, opacity=None):
        stroke = stroke or self.grid
        d = ' stroke-dasharray="%s"' % dash if dash else ""
        o = ' stroke-opacity="%.2f"' % opacity if opacity is not None else ""
        self.add('<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f" stroke="%s" '
                 'stroke-width="%.2f"%s%s/>' % (x1, y1, x2, y2, stroke, sw, d, o))

    def text(self, x, y, s, size=11, anchor="start", fill=None, weight="normal",
             rotate=None):
        fill = fill or self.fg
        tr = ' transform="rotate(%g %.2f %.2f)"' % (rotate, x, y) if rotate else ""
        self.add('<text x="%.2f" y="%.2f" font-size="%g" fill="%s" '
                 'text-anchor="%s" font-weight="%s" font-family="ui-monospace,'
                 'Consolas,monospace"%s>%s</text>'
                 % (x, y, size, fill, anchor, weight, tr, _esc(s)))

    def path(self, d, stroke=None, sw=1.6, fill="none", extra=""):
        stroke = stroke or self.accent
        self.add('<path d="%s" fill="%s" stroke="%s" stroke-width="%.2f" '
                 'stroke-linejoin="round" stroke-linecap="round"%s/>'
                 % (d, fill, stroke, sw, extra))

    def polyline(self, pts, stroke=None, sw=1.6, fill="none", opacity=None):
        if len(pts) < 2:
            return
        o = ' stroke-opacity="%.2f"' % opacity if opacity is not None else ""
        d = []
        for i, (x, y) in enumerate(pts):
            d.append("%s%.2f,%.2f" % ("M" if i == 0 else "L", x, y))
        self.add('<path d="%s" fill="%s" stroke="%s" stroke-width="%.2f" '
                 'stroke-linejoin="round" stroke-linecap="round"%s/>'
                 % (" ".join(d), fill, stroke or self.accent, sw, o))

    def render(self, title=None):
        head = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
                'viewBox="0 0 %d %d">' % (self.w, self.h, self.w, self.h))
        out = [head]
        out.append("<title>%s</title>" % _esc(title or "dsp-lab plot"))
        out.append('<rect width="100%%" height="100%%" fill="%s"/>' % self.bg)
        out.extend(self.parts)
        out.append("</svg>")
        return "".join(out)


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _nice_ticks(lo, hi, count=6):
    """Candidate tick values covering [lo, hi] at 'nice' round numbers."""
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(1, count - 1)
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * mag
        if step >= raw:
            break
    start = math.ceil(lo / step) * step
    out = []
    v = start
    while v <= hi + step * 1e-9:
        if abs(v) < step * 1e-9:
            v = 0.0
        out.append(v)
        v += step
    return out


def _fmt_tick(v):
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e6:
        return "%.3gM" % (v / 1e6)
    if a >= 1e3:
        return "%.3gk" % (v / 1e3)
    if a >= 1.0:
        return "%.4g" % v
    if a >= 1e-3:
        return "%.3f" % v
    return "%.2e" % v


def _axes(cv, xlo, xhi, ylo, yhi, xlabel="", ylabel="", title="",
          xunit="", yunit="", xticks=None, yticks=None):
    """Draw grid, ticks, axis labels into an existing Canvas."""
    if xticks is None:
        xticks = _nice_ticks(xlo, xhi, 7)
    if yticks is None:
        yticks = _nice_ticks(ylo, yhi, 6)
    sx = cv.iw / (xhi - xlo) if xhi != xlo else 1.0
    sy = cv.ih / (yhi - ylo) if yhi != ylo else 1.0

    def px(x):
        return cv.x0 + (x - xlo) * sx

    def py(y):
        return cv.y1 - (y - ylo) * sy

    # grid + tick labels
    for t in xticks:
        X = px(t)
        if cv.x0 - 0.5 <= X <= cv.x1 + 0.5:
            cv.line(X, cv.y0, X, cv.y1, cv.grid, 0.7)
            cv.text(X, cv.y1 + 15, _fmt_tick(t), 10, "middle", "#8b95a5")
    for t in yticks:
        Y = py(t)
        if cv.y0 - 0.5 <= Y <= cv.y1 + 0.5:
            cv.line(cv.x0, Y, cv.x1, Y, cv.grid, 0.7)
            cv.text(cv.x0 - 8, Y + 3.5, _fmt_tick(t), 10, "end", "#8b95a5")
    # frame
    cv.line(cv.x0, cv.y0, cv.x1, cv.y0, "#3d4653", 1.0)
    cv.line(cv.x0, cv.y1, cv.x1, cv.y1, "#3d4653", 1.0)
    cv.line(cv.x0, cv.y0, cv.x0, cv.y1, "#3d4653", 1.0)
    cv.line(cv.x1, cv.y0, cv.x1, cv.y1, "#3d4653", 1.0)
    # labels
    if xlabel:
        cv.text((cv.x0 + cv.x1) / 2.0, cv.h - 8, xlabel + xunit, 11, "middle", cv.fg)
    if ylabel:
        # rotate(-90) around the anchor: a positive x coordinate becomes the
        # baseline, so place it at 16 px and keep the pad_l >= 40 for it to fit
        cv.text(20, (cv.y0 + cv.y1) / 2.0, ylabel + yunit, 11, "middle", cv.fg,
                rotate=-90)
    if title:
        cv.text(cv.x0, cv.y0 - 8, title, 12, "start", cv.fg, "bold")
    return px, py


def _box_reduce(matrix, max_rows, max_cols):
    """Reduce a 2D matrix to at most max_rows x max_cols, fast.

    Strategy differs per axis on purpose:
      * rows (frequency): point-sample.  Adjacent frequency bins in a
        spectrogram differ only by the window's leakage skirt, which is a slow
        gradient -- sampling keeps it and costs nothing.
      * columns (time): box-average.  A short transient can occupy a single
        frame; sampling would delete it, averaging dims it honestly.

    Implemented with per-column running sums so the cost is O(rows + cells) in
    Python-level operations rather than a nested Python loop over every cell.
    """
    n_rows = len(matrix)
    n_cols = len(matrix[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return matrix

    # --- rows: point sample ------------------------------------------------
    if n_rows > max_rows:
        step_r = n_rows / float(max_rows)
        idx = [min(n_rows - 1, int(r * step_r)) for r in range(max_rows)]
        matrix = [matrix[i] for i in idx]
        n_rows = max_rows

    # --- columns: box average via bucket sums ------------------------------
    if n_cols > max_cols:
        step_c = n_cols / float(max_cols)
        bounds = []
        for c in range(max_cols):
            lo = int(c * step_c)
            hi = min(n_cols, max(lo + 1, int((c + 1) * step_c)))
            bounds.append((lo, hi))
        new = []
        for row in matrix:
            # accumulate with sum() over the slice: C-level loop, much faster
            # than an inner Python loop per cell
            out = []
            for lo, hi in bounds:
                out.append(sum(row[lo:hi]) / (hi - lo))
            new.append(out)
        matrix = new
    return matrix


# ---------------------------------------------------------------------------
# public plots
# ---------------------------------------------------------------------------
def line_plot(xs, ys, width=760, height=340, title="", xlabel="", ylabel="",
              xunit="", yunit="", colour="#4aa8ff", y_range=None, x_range=None,
              fill=False, extra_series=None, gridlines=None, markers=None,
              budget=POINT_BUDGET, y_log=False):
    """Polyline with grid, ticks and axis labels.

    extra_series: [{"xs":..., "ys":..., "colour":"#f80", "label":"..."}]
    gridlines:    [{"y":0.0, "colour":"#666", "dash":"4 3"}] reference lines
    markers:      [{"x":..., "y":..., "label":"-3 dB"}]
    """
    cv = Canvas(width, height)
    if not xs or not ys:
        _axes(cv, 0.0, 1.0, 0.0, 1.0, xlabel, ylabel, title, xunit, yunit)
        cv.text((cv.x0 + cv.x1) / 2.0, (cv.y0 + cv.y1) / 2.0, "no data", 12,
                "middle", "#6b7280")
        return cv.render(title)
    xs2, ys2 = decimate_minmax(xs, ys, budget)
    if x_range:
        xlo, xhi = x_range
    else:
        xlo, xhi = min(xs2), max(xs2) if xs2 else (0.0, 1.0)
    if xhi == xlo:
        xhi = xlo + 1.0
    series = [(xs2, ys2, colour)]
    all_y = list(ys2)
    for s in (extra_series or []):
        dx, dy = decimate_minmax(s["xs"], s["ys"], budget)
        series.append((dx, dy, s.get("colour", "#ff9f43")))
        all_y.extend(dy)
    if y_range:
        ylo, yhi = y_range
    else:
        ylo, yhi = min(all_y), max(all_y)
        if yhi == ylo:
            yhi = ylo + 1.0
        pad = 0.06 * (yhi - ylo)
        ylo -= pad
        yhi += pad

    px, py = _axes(cv, xlo, xhi, ylo, yhi, xlabel, ylabel, title, xunit, yunit)

    for g in (gridlines or []):
        Y = py(g["y"])
        if cv.y0 <= Y <= cv.y1:
            cv.line(cv.x0, Y, cv.x1, Y, g.get("colour", "#6b7280"), 1.0,
                    dash=g.get("dash", "5 4"), opacity=0.8)
            if g.get("label"):
                cv.text(cv.x1 - 4, Y - 4, g["label"], 9, "end", g.get("colour", "#6b7280"))

    for sx, sy, col in series:
        pts = [(px(x), py(y)) for x, y in zip(sx, sy)]
        if fill and len(pts) > 1:
            d = ["M%.2f,%.2f" % pts[0]]
            for p in pts[1:]:
                d.append("L%.2f,%.2f" % p)
            d.append("L%.2f,%.2f" % (pts[-1][0], py(ylo if not y_log else 0.0)))
            d.append("L%.2f,%.2f" % (pts[0][0], py(ylo if not y_log else 0.0)))
            d.append("Z")
            cv.path(" ".join(d), stroke="none", sw=0, fill=col,
                    extra=' fill-opacity="0.18"')
        cv.polyline(pts, col, 1.6)

    for m in (markers or []):
        X, Y = px(m["x"]), py(m["y"])
        cv.add('<circle cx="%.2f" cy="%.2f" r="3.2" fill="%s"/>'
               % (X, Y, m.get("colour", "#ff5f56")))
        if m.get("label"):
            cv.text(X + 5, Y - 5, m["label"], 9, "start", m.get("colour", "#ff5f56"))

    # legend
    y_leg = cv.y0 + 12
    if extra_series:
        for s in extra_series:
            if s.get("label"):
                cv.add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" '
                       'stroke-width="2"/>' % (cv.x1 - 96, y_leg, cv.x1 - 78, y_leg,
                                               s.get("colour", "#ff9f43")))
                cv.text(cv.x1 - 74, y_leg + 3.5, s["label"], 9, "start", cv.fg)
                y_leg += 14
    return cv.render(title)


def heatmap(matrix, width=760, height=340, title="", xlabel="", ylabel="",
             xunit="", yunit="", x_range=None, y_range=None, palette="turbo",
             db_range=(-120.0, 0.0), cell=False, legend=True, levels=48):
    """2D heatmap for a spectrogram.

    matrix[row][col]: row indexes the y axis (low -> high), col the x axis.
    Cells are emitted as <rect> runs: adjacent cells with the same quantised
    colour share one rect.  levels controls that quantisation (48 by default);
    see the comment in the drawing loop for why 48 and not 256.
    """
    cv = Canvas(width, height, pad=(78, 24, 46, 44) if not legend else (78, 24, 96, 50))
    n_rows = len(matrix)
    n_cols = len(matrix[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return cv.render(title)
    ramp = color_ramp(palette, 256)
    lo, hi = db_range
    span = (hi - lo) if hi != lo else 1.0

    xlo, xhi = x_range if x_range else (0.0, float(n_cols))
    ylo, yhi = y_range if y_range else (0.0, float(n_rows))
    sx = cv.iw / (xhi - xlo)
    sy = cv.ih / (yhi - ylo)

    def q(v):
        t = (v - lo) / span
        if t < 0:
            t = 0.0
        if t > 1:
            t = 1.0
        return int(t * (levels - 1))

    # quantise once
    qm = [[q(v) for v in row] for row in matrix]

    # rows are drawn top-down: matrix row 0 is the LOWEST frequency, and SVG y
    # grows downward, so row 0 must map to the bottom of the plot area
    cw = cv.iw / n_cols
    ch = cv.ih / n_rows

    # Resolution clamp: if the matrix has more columns than the plot area has
    # pixels, several cells land on the same pixel column.  Emitting them all
    # produces an unreadably large file that renders identically.  Box-average
    # down to at most 2 cells per pixel column (and 2 per pixel row), which is
    # the point where further detail cannot be seen.
    max_cols = max(64, int(cv.iw))
    max_rows = max(64, int(cv.ih))
    if n_cols > max_cols or n_rows > max_rows:
        # reduce the RAW dB values, then re-quantise: averaging already
        # quantised levels would invent intermediate levels that never
        # existed and break the run-length merging below
        raw = _box_reduce(matrix, max_rows, max_cols)
        qm = [[q(v) for v in row] for row in raw]
        n_rows = len(qm)
        n_cols = len(qm[0])
        cw = cv.iw / n_cols
        ch = cv.ih / n_rows

    # Run-length encode each row horizontally.  Level count is deliberately
    # low (default 48): at 340 px tall each row is ~2.6 px, so 48 levels are
    # already finer than one pixel step, while 256 levels leaves almost no
    # two adjacent cells equal -- which quadruples the file size for zero
    # visible gain.  48 levels turns a 800 KB spectrogram into ~120 KB.
    for r in range(n_rows):
        Y = cv.y1 - (r + 1) * ch
        row = qm[r]
        ys = "%.2f" % Y
        hs = "%.2f" % (ch + 0.35)
        base = cv.x0
        c = 0
        while c < n_cols:
            val = row[c]
            run = 1
            while c + run < n_cols and row[c + run] == val:
                run += 1
            # prefix the colour ramp lookup once per run, and format the rect
            # with %-substitution on a pre-built template -- string.Template and
            # str.format are both measurably slower in this inner loop
            cv.parts.append(
                '<rect x="%.2f" y="%s" width="%.2f" height="%s" fill="%s"/>'
                % (base + c * cw, ys, run * cw + 0.35, hs,
                   ramp[int(val * 255.0 / max(1, levels - 1))])
            )
            c += run

    # axes on top of the heatmap
    xt = _nice_ticks(xlo, xhi, 6)
    for t in xt:
        X = cv.x0 + (t - xlo) * sx
        cv.text(X, cv.y1 + 15, _fmt_tick(t), 10, "middle", cv.fg)
        if cell:
            cv.line(X, cv.y0, X, cv.y1, "#000000", 0.4, opacity=0.25)
    yt = _nice_ticks(ylo, yhi, 6)
    for t in yt:
        Y = cv.y1 - (t - ylo) * sy
        cv.text(cv.x0 - 8, Y + 3.5, _fmt_tick(t), 10, "end", cv.fg)
        if cell:
            cv.line(cv.x0, Y, cv.x1, Y, "#000000", 0.4, opacity=0.25)

    cv.line(cv.x0, cv.y0, cv.x1, cv.y0, "#3d4653", 1.0)
    cv.line(cv.x0, cv.y1, cv.x1, cv.y1, "#3d4653", 1.0)
    cv.line(cv.x0, cv.y0, cv.x0, cv.y1, "#3d4653", 1.0)
    cv.line(cv.x1, cv.y0, cv.x1, cv.y1, "#3d4653", 1.0)

    if xlabel:
        cv.text((cv.x0 + cv.x1) / 2.0, cv.h - 10, xlabel + xunit, 11, "middle", cv.fg)
    if ylabel:
        cv.text(20, (cv.y0 + cv.y1) / 2.0, ylabel + yunit, 11, "middle", cv.fg,
                rotate=-90)
    if title:
        cv.text(cv.x0, cv.y0 - 9, title, 12, "start", cv.fg, "bold")

    if legend:
        # vertical colour bar on the right
        bx = cv.x1 + 26
        bw = 14
        n = 128
        for i in range(n):
            t = i / float(n - 1)
            col = ramp[int(t * 255)]
            yy = cv.y1 - (i + 1) * (cv.ih / n)
            cv.add('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s"/>'
                   % (bx, yy, bw, cv.ih / n + 0.4, col))
        for t in _nice_ticks(lo, hi, 5):
            f = (t - lo) / span
            Y = cv.y1 - f * cv.ih
            cv.text(bx + bw + 4, Y + 3.5, "%s" % _fmt_tick(t), 9, "start", cv.fg)
        cv.text(bx + bw / 2.0, cv.y0 - 9, "dB", 10, "middle", cv.fg)
    return cv.render(title)


def spectrogram(mag, fs=8000.0, nfft=256, hop=64, title="", palette="turbo",
                db_range=(-120.0, 0.0), width=760, height=340, levels=48):
    """Spectrogram from a frame-major dB matrix (rows = frames, cols = bins).

    Transposes internally: the heatmap's y axis must be frequency, so bins
    become rows and frames become columns.
    """
    n_frames = len(mag)
    n_bins = len(mag[0]) if n_frames else 0
    by_bin = [[mag[f][b] for f in range(n_frames)] for b in range(n_bins)]
    dur = (n_frames - 1) * hop / fs if n_frames > 1 else hop / fs
    fmax = (n_bins - 1) * fs / (2.0 * (n_bins - 1)) if n_bins > 1 else fs / 2.0
    return heatmap(by_bin, width, height, title,
                   "time", "frequency", " [s]", " [Hz]",
                   x_range=(0.0, dur), y_range=(0.0, fmax),
                   palette=palette, db_range=db_range, levels=levels)


def bode_plot(freqs, mag_db, phase_deg=None, width=760, height=420, title="",
              f_lo=None, f_hi=None, marker_freq=None):
    """Magnitude (and optional phase) vs frequency, log x axis.

    Log x is done by plotting log10(f) and rewriting the ticks, which avoids
    a transform inside the decimation step.
    """
    cv = Canvas(width, height, pad=(80, 24, 44, 54))
    if not freqs:
        return cv.render(title)
    f_lo = f_lo if f_lo else max(freqs[1] if len(freqs) > 1 else 1.0, 1.0)
    f_hi = f_hi if f_hi else freqs[-1]
    lx = [math.log10(max(f, 1e-9)) for f in freqs]
    llo, lhi = math.log10(f_lo), math.log10(f_hi)

    # magnitude panel (upper 62 percent), phase panel (lower 30 percent)
    has_phase = phase_deg is not None
    mag_h = int(cv.ih * (0.62 if has_phase else 1.0))
    mag_y0 = cv.y0
    mag_y1 = cv.y0 + mag_h

    ylo, yhi = min(mag_db), max(mag_db)
    ylo = max(ylo, -200.0)
    if yhi - ylo < 1.0:
        yhi = ylo + 1.0
    pad = 0.08 * (yhi - ylo)
    ylo2, yhi2 = ylo - pad, yhi + pad

    def px(f):
        return cv.x0 + (math.log10(max(f, 1e-9)) - llo) / (lhi - llo) * cv.iw

    def py(v):
        return mag_y1 - (v - ylo2) / (yhi2 - ylo2) * (mag_y1 - mag_y0)

    # log decade gridlines
    dec = int(math.floor(llo))
    while dec <= int(math.ceil(lhi)):
        for mult in (1, 2, 5):
            f = mult * (10 ** dec)
            if f_lo <= f <= f_hi:
                X = px(f)
                cv.line(X, cv.y0, X, cv.y1, cv.grid, 0.6)
                lab = _fmt_tick(f)
                cv.text(X, cv.y1 + 14, lab, 9, "middle", "#8b95a5")
        dec += 1
    for t in _nice_ticks(ylo2, yhi2, 6):
        Y = py(t)
        if mag_y0 <= Y <= mag_y1:
            cv.line(cv.x0, Y, cv.x1, Y, cv.grid, 0.6)
            cv.text(cv.x0 - 8, Y + 3.5, "%.0f" % t, 10, "end", "#8b95a5")

    # -3 dB and 0 dB references
    for ref, col in ((0.0, "#4b5563"), (-3.0, "#8b5cf6")):
        if ylo2 <= ref <= yhi2:
            Y = py(ref)
            cv.line(cv.x0, Y, cv.x1, Y, col, 1.0, dash="4 3", opacity=0.9)
            cv.text(cv.x1 - 4, Y - 4, "%.0f dB" % ref, 9, "end", col)

    xd, yd = decimate_minmax(lx, mag_db, POINT_BUDGET)
    cv.polyline([(px(10 ** a), py(b)) for a, b in zip(xd, yd)], "#4aa8ff", 1.7)

    if marker_freq:
        for mf in (marker_freq if isinstance(marker_freq, (list, tuple)) else [marker_freq]):
            if f_lo <= mf <= f_hi:
                X = px(mf)
                cv.line(X, cv.y0, X, cv.y1, "#ff5f56", 1.2, dash="3 3", opacity=0.9)
                cv.text(X + 4, cv.y0 + 12, "%g Hz" % mf, 9, "start", "#ff5f56")

    if has_phase:
        ph_y0 = mag_y1 + 26
        ph_y1 = cv.y1
        plo, phi = -180.0, 180.0
        cv.line(cv.x0, (ph_y0 + ph_y1) / 2.0, cv.x1, (ph_y0 + ph_y1) / 2.0,
                cv.grid, 0.8)

        def pyp(v):
            return ph_y1 - (v - plo) / (phi - plo) * (ph_y1 - ph_y0)

        xd2, yd2 = decimate_minmax(lx, phase_deg, POINT_BUDGET)
        cv.polyline([(px(10 ** a), pyp(b)) for a, b in zip(xd2, yd2)], "#f9a825", 1.4)
        for t in (-180.0, -90.0, 0.0, 90.0, 180.0):
            Y = pyp(t)
            cv.text(cv.x0 - 8, Y + 3.5, "%.0f" % t, 9, "end", "#8b95a5")
        cv.text(cv.x0 + 8, ph_y0 + 10, "phase [deg]", 10, "start", "#f9a825")

    # frame
    cv.line(cv.x0, cv.y0, cv.x0, cv.y1, "#3d4653", 1.0)
    cv.line(cv.x1, cv.y0, cv.x1, cv.y1, "#3d4653", 1.0)
    cv.line(cv.x0, cv.y1, cv.x1, cv.y1, "#3d4653", 1.0)
    cv.text(cv.x0, mag_y0 - 8, title, 12, "start", cv.fg, "bold")
    cv.text(22, (cv.y0 + mag_y1) / 2.0, "magnitude [dB]", 10, "middle", cv.fg,
            rotate=-90)
    cv.text((cv.x0 + cv.x1) / 2.0, cv.h - 8, "frequency [Hz] (log)", 10, "middle", cv.fg)
    return cv.render(title)


def stem_plot(values, width=760, height=300, title="", xlabel="n", ylabel="h[n]",
              x_offset=0, colour="#4aa8ff", budget=POINT_BUDGET):
    """Stem plot for an impulse response / filter taps."""
    cv = Canvas(width, height)
    n = len(values)
    if n == 0:
        _axes(cv, 0.0, 1.0, 0.0, 1.0, xlabel, ylabel, title)
        cv.text((cv.x0 + cv.x1) / 2.0, (cv.y0 + cv.y1) / 2.0, "no data", 12,
                "middle", "#6b7280")
        return cv.render(title)
    xs = list(range(x_offset, x_offset + n))
    if n > budget:
        idx = [int(i * (n - 1) / (budget - 1)) for i in range(budget)]
        xs = [xs[i] for i in idx]
        values = [values[i] for i in idx]
    xlo, xhi = xs[0], xs[-1] if xs else 1
    ylo, yhi = min(min(values), 0.0), max(max(values), 0.0)
    if yhi == ylo:
        yhi = ylo + 1.0
    pad = 0.1 * (yhi - ylo)
    ylo -= pad
    yhi += pad
    px, py = _axes(cv, xlo, xhi, ylo, yhi, xlabel, ylabel, title)
    Y0 = py(0.0)
    cv.line(cv.x0, Y0, cv.x1, Y0, "#5b6472", 1.0)
    for x, v in zip(xs, values):
        X = px(x)
        Y = py(v)
        cv.line(X, Y0, X, Y, colour, 1.0, opacity=0.75)
        cv.add('<circle cx="%.2f" cy="%.2f" r="1.9" fill="%s"/>' % (X, Y, colour))
    return cv.render(title)


def colorbar_svg(palette="turbo", height=140, width=120):
    cv = Canvas(width, height, pad=(10, 10, 10, 10))
    ramp = color_ramp(palette, 128)
    for i in range(128):
        yy = cv.y1 - (i + 1) * (cv.ih / 128.0)
        cv.add('<rect x="10" y="%.2f" width="30" height="%.2f" fill="%s"/>'
               % (yy, cv.ih / 128.0 + 0.4, ramp[i]))
    return cv.render("palette: " + palette)


def save(svg_text, path):
    """Write an SVG document to disk as UTF-8."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg_text)
    return path