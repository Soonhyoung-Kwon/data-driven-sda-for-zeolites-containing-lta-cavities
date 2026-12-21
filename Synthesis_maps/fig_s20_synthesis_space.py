"""Figure S20: synthesis space of LTA, UFI, LTA + UFI and other products.

Each run in Table S8 is classified by whether LTA and/or UFI appears in its
product. A multinomial logistic regression with linear and quadratic terms in
NaOH/Si, Al/Si and K222/Si is fitted to all runs. For each K222/Si (0.10, 0.15,
0.25 and 0.35) the runs and the predicted categories are drawn in a
Na2O-Al2O3-SiO2 ternary diagram (mole fractions, Na2O = NaOH/2, Al2O3 = Al/2),
with the regions shown only inside the composition range sampled at that level.
The script also prints the leave-one-composition-out balanced accuracy of the
regression.

Usage:
    python fig_s20_synthesis_space.py [--data CSV] [--out PREFIX] [--skip-heldout]
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from scipy.spatial import ConvexHull
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = Path(__file__).resolve().parent
CATEGORIES = ["Others", "LTA", "UFI", "LTA + UFI"]          # class codes 0-3
COLORS = ["gray", "red", "yellow", "orange"]
C_GRID = (0.03, 0.1, 0.3, 1, 3, 10, 30, 100)                # smoothest first; ties keep the smaller C
K222_LEVELS = (0.10, 0.15, 0.25, 0.35)
TICK_STEP = 0.04                                            # ternary window and ticks snap to multiples of this
N_GRID = 700                                                # pixels across the triangle for the regions
FIG_WIDTH = 6.5                                             # inches; the height follows from the content
TITLE_GAP_PT = 1.5 * 1.2 * 9                                # 1.5 blank lines of 9-pt text between a panel title and the tick labels below it
ROW_GAP_PT = 30                                             # space between the two rows of panels (more than TITLE_GAP_PT, so each title sits with its own panel)
MARGIN_PT = 6                                               # space above the top row and below the bottom row
MARKER_AREA, MARKER_EDGE = 18, 0.9                          # pt^2, pt
S3 = math.sqrt(3) / 2


def classify(result):
    """Category of a product: LTA and/or UFI present (with or without other phases), else Others."""
    phases = str(result).upper().replace("(", "").replace(")", "").replace(" ", "").split("+")
    lta, ufi = "LTA" in phases, "UFI" in phases
    return 3 if (lta and ufi) else 1 if lta else 2 if ufi else 0


def load_table(path):
    df = pd.read_csv(path, dtype={"Result": str})
    X = df[["Na_Si", "Al_Si", "K222_Si"]].to_numpy(float)
    y = df["Result"].map(classify).to_numpy()
    # runs with the same gel composition form one group for cross-validation
    groups = pd.factorize(pd.Series([tuple(r) for r in np.round(X, 4)]))[0]
    return df["run"].to_numpy(int), X, y, groups


def make_model(C):
    return make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def balanced_accuracy(y, pred):
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def choose_C(X, y, groups):
    """C with the best leave-one-composition-out balanced accuracy.

    Leaving out one composition at a time involves no random split, so the
    choice does not depend on the order of the rows in the table.
    """
    best_score, best_C = -1.0, None
    for C in C_GRID:
        pred = np.empty(len(y), int)
        for train, test in LeaveOneGroupOut().split(X, y, groups):
            pred[test] = make_model(C).fit(X[train], y[train]).predict(X[test])
        score = balanced_accuracy(y, pred)
        if score > best_score + 1e-12:
            best_score, best_C = score, C
    return best_C


def heldout_predictions(X, y, groups, n_jobs=-1):
    """Leave one composition out; C is chosen again within each training set."""
    def one(g):
        test = groups == g
        C = choose_C(X[~test], y[~test], groups[~test])
        return g, make_model(C).fit(X[~test], y[~test]).predict(X[test])

    pred = np.empty(len(y), int)
    for g, p in Parallel(n_jobs=n_jobs)(delayed(one)(g) for g in np.unique(groups)):
        pred[groups == g] = p
    return pred


def bootstrap_interval(y, pred, groups, n=2000, seed=0):
    """95 % interval of the balanced accuracy, resampling compositions."""
    rng = np.random.default_rng(seed)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    scores = [balanced_accuracy(y[idx], pred[idx])
              for idx in (np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
                          for _ in range(n))]
    return np.percentile(scores, [2.5, 97.5])


def ternary_window(X):
    """Mole fractions (Al2O3, Na2O, SiO2) of each gel and one zoom window for all panels.

    Each lower limit is the smallest fraction rounded down to a multiple of
    TICK_STEP, and every axis spans d = 1 - (sum of the lower limits), so the
    zoomed coordinates u, v, w still add up to one.
    """
    na, al = X[:, 0], X[:, 1]
    total = al / 2 + na / 2 + 1.0
    frac = np.column_stack((al / 2 / total, na / 2 / total, 1.0 / total))
    lo = TICK_STEP * np.floor(frac.min(axis=0) / TICK_STEP + 1e-9)
    return frac, lo, 1.0 - lo.sum()


def to_xy(uvw):
    """Zoomed ternary coordinates to the plane: Al2O3 bottom left, Na2O bottom right, SiO2 top."""
    return np.column_stack((uvw[:, 1] + 0.5 * uvw[:, 2], S3 * uvw[:, 2]))


def spread_overlaps(anchor, cat, region, cells, cell, diameter):
    """Move apart circles that would hide one another (positions and sizes in inches).

    A circle closer than half a circle to another is moved half a circle toward
    the nearest region of its own category; crowded circles are then pushed apart
    until their centres are 0.95 circle widths apart. Circles that do not crowd
    another stay at their true place.
    """
    n = len(anchor)
    dist = np.hypot(*(anchor[:, None, :] - anchor[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(dist, np.inf)
    moved = (dist < 0.5 * diameter).any(axis=1)
    pos = anchor.copy()
    for i in np.where(moved)[0]:
        mine = region == cat[i]
        if mine.any():
            d = cells[mine] - anchor[i]
            k = np.argmin(np.hypot(d[:, 0], d[:, 1]))
            length = math.hypot(*d[k])
            if length >= 1.5 * cell:
                pos[i] = anchor[i] + 0.5 * diameter * d[k] / length
    for _ in range(2000):
        changed = False
        for a in range(n):
            for b in range(a + 1, n):
                if not (moved[a] or moved[b]):
                    continue
                d = pos[b] - pos[a]
                length = math.hypot(*d)
                if length < 0.95 * diameter - 1e-9:
                    u = d / length if length > 1e-9 else np.array([0.0, 1.0])
                    push = 0.95 * diameter - length
                    changed = True
                    if moved[a] and moved[b]:
                        pos[a] -= u * push / 2
                        pos[b] += u * push / 2
                    elif moved[a]:
                        pos[a] -= u * push
                    else:
                        pos[b] += u * push
        if not changed:
            break
    return pos


def draw(run, X, y, model):
    # DejaVu Sans ships with matplotlib, so the figure looks the same on every machine
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})
    k222 = X[:, 2]
    frac, lo, d = ternary_window(X)
    pts = to_xy((frac - lo) / d)

    # pixel grid over the triangle, mapped back to NaOH/Si and Al/Si for the regions
    gx, gy = np.meshgrid((np.arange(N_GRID) + 0.5) / N_GRID, (np.arange(N_GRID) + 0.5) / N_GRID * S3)
    gw = gy / S3
    gv = gx - 0.5 * gw
    gu = 1 - gv - gw
    in_triangle = (gu >= 0) & (gv >= 0) & (gw >= 0)
    f_al, f_na, f_si = lo[0] + gu * d, lo[1] + gv * d, lo[2] + gw * d
    g_na, g_al = 2 * f_na / f_si, 2 * f_al / f_si

    diameter = (2 * math.sqrt(MARKER_AREA / math.pi) + MARKER_EDGE) / 72      # inches
    cmap = ListedColormap(COLORS)
    # provisional height, tall enough that the panel width sets the scale; the height is fitted to the content at the end
    fig, axs = plt.subplots(2, 2, figsize=(FIG_WIDTH, 6.0), gridspec_kw=dict(left=0.02, right=0.80, top=0.95,
                                                                              bottom=0.03, wspace=0.10, hspace=0.12))
    for ax in axs.ravel():
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-0.24, 1.24)
        ax.set_ylim(-0.2, S3 + 0.12)
    fig.canvas.draw()                                   # fixes the axes boxes before positions are taken

    centre = np.array([0.5, S3 / 3])

    def outward(p1, p2):
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
        e = p2 - p1
        n = np.array([e[1], -e[0]])
        n = n if np.dot(n, 0.5 * (p1 + p2) - centre) > 0 else -n
        return n / np.linalg.norm(n)

    n_bottom, n_right, n_left = outward((0, 0), (1, 0)), outward((1, 0), (0.5, S3)), outward((0.5, S3), (0, 0))
    ticks = [round(TICK_STEP * k, 10) for k in range(int(round(d / TICK_STEP)) + 1)]

    for ax, level in zip(axs.ravel(), K222_LEVELS):
        sel = np.where(np.round(k222, 2) == level)[0]
        region = np.full(gx.shape, np.nan)
        region[in_triangle] = model.predict(np.column_stack((g_na[in_triangle], g_al[in_triangle],
                                                             np.full(in_triangle.sum(), level))))
        corners = np.unique(pts[sel], axis=0)
        hull = MplPath(corners[ConvexHull(corners).vertices])
        inside = hull.contains_points(np.column_stack((gx.ravel(), gy.ravel())), radius=1e-9).reshape(gx.shape)
        ax.imshow(np.where(inside & in_triangle, region, np.nan), origin="lower", extent=(0, 1, 0, S3),
                  cmap=cmap, vmin=-0.5, vmax=3.5, alpha=0.6, interpolation="nearest", zorder=0)
        ax.plot([0, 1, 0.5, 0], [0, 0, S3, 0], color="black", lw=1.5, zorder=2)

        for t in ticks:                                 # bottom: Na2O, right: SiO2, left: Al2O3
            for p, n, val, off in ((np.array([t / d, 0.0]), n_bottom, lo[1] + t, 0.07),
                                   (np.array([1 - 0.5 * t / d, S3 * t / d]), n_right, lo[2] + t, 0.09),
                                   (np.array([0.5 - 0.5 * t / d, S3 * (1 - t / d)]), n_left, lo[0] + t, 0.09)):
                ax.plot(*zip(p, p + 0.025 * n), color="black", lw=1.0)
                ax.text(*(p + off * n), f"{val:.2f}", ha="center", va="center", fontsize=7)
        ax.text(*(np.array([0.25, S3 / 2]) + 0.25 * n_left), r"$\mathregular{Al_2O_3}$", ha="center", va="center",
                fontsize=9, fontweight="bold", rotation=60)
        ax.text(*(np.array([0.5, 0.0]) + 0.16 * n_bottom), r"$\mathregular{Na_2O}$", ha="center", va="center", fontsize=9,
                fontweight="bold")
        ax.text(*(np.array([0.75, S3 / 2]) + 0.25 * n_right), r"$\mathregular{SiO_2}$", ha="center", va="center",
                fontsize=9, fontweight="bold", rotation=-60)
        # panel title TITLE_GAP_PT above the highest tick label (the ones at the SiO2 apex)
        renderer = fig.canvas.get_renderer()
        top_px = max(t.get_window_extent(renderer).y1 for t in ax.texts)
        top = ax.transData.inverted().transform((0.0, top_px))[1]
        ax.annotate(f"K222/Si = {level:.2f}", xy=(-0.2, top), xytext=(0, TITLE_GAP_PT), textcoords="offset points",
                    ha="left", va="bottom", fontsize=9)

        # overlap handling in inches, so that it does not depend on the axis scale
        box = ax.get_position()
        scale = box.width * FIG_WIDTH / (ax.get_xlim()[1] - ax.get_xlim()[0])
        regions = np.where(in_triangle, region, -1).ravel()
        cells = np.column_stack((gx.ravel(), gy.ravel())) * scale
        cell = math.hypot(scale / N_GRID, scale * S3 / N_GRID)
        pos = spread_overlaps(pts[sel] * scale, y[sel], regions, cells, cell, diameter) / scale
        ax.scatter(pos[:, 0], pos[:, 1], s=MARKER_AREA, c=[COLORS[c] for c in y[sel]], edgecolors="k",
                   linewidths=MARKER_EDGE, zorder=3, clip_on=False)

    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor=COLORS[k], markeredgecolor="k",
                      markersize=6.5 * math.sqrt(MARKER_AREA / 32), label=CATEGORIES[k]) for k in (3, 2, 1, 0)]
    fit_height(fig, axs)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.80, 0.52), frameon=False,
               fontsize=9, title="Category", title_fontsize=9)
    return fig


def fit_height(fig, axs):
    """Trim each panel's y range to its drawn content and set the figure height to match.

    The panel width, and with it the scale of the drawing, stays as it is, so
    nothing inside a panel moves. Only the empty space above and below the
    panels changes: ROW_GAP_PT between the rows and MARGIN_PT at the top and bottom.
    """
    renderer = fig.canvas.get_renderer()
    lo, hi = np.inf, -np.inf
    for ax in axs.ravel():
        boxes = [a.get_window_extent(renderer) for a in (*ax.texts, *ax.lines, *ax.collections)]
        y = ax.transData.inverted().transform([(0.0, min(b.y0 for b in boxes)), (0.0, max(b.y1 for b in boxes))])[:, 1]
        lo, hi = min(lo, y[0]), max(hi, y[1])
    x0, x1 = axs[0, 0].get_xlim()
    width_in = axs[0, 0].get_position().width * FIG_WIDTH
    height_in = width_in * (hi - lo) / (x1 - x0)                # equal aspect: the panel height that fits the content
    gap_in, margin_in = ROW_GAP_PT / 72, MARGIN_PT / 72
    fig_h = 2 * margin_in + 2 * height_in + gap_in
    for ax in axs.ravel():
        ax.set_ylim(lo, hi)
    fig.set_size_inches(FIG_WIDTH, fig_h)
    # the grid was made with its own spacing, so it is updated directly (fig.subplots_adjust would not reach it)
    axs[0, 0].get_subplotspec().get_gridspec().update(top=1 - margin_in / fig_h, bottom=margin_in / fig_h,
                                                      hspace=gap_in / height_in)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=HERE / "data" / "table_s8_lta_ufi.csv")
    parser.add_argument("--out", type=Path, default=HERE / "FigS20_synthesis_space")
    parser.add_argument("--skip-heldout", action="store_true",
                        help="skip the held-out check (a few minutes on two cores)")
    args = parser.parse_args()

    run, X, y, groups = load_table(args.data)
    counts = ", ".join(f"{CATEGORIES[k]} {int((y == k).sum())}" for k in (1, 2, 3, 0))
    print(f"{len(y)} runs, {len(np.unique(groups))} compositions ({counts})")

    C = choose_C(X, y, groups)
    model = make_model(C).fit(X, y)
    print(f"C = {C}; runs in the region of their own category: {(model.predict(X) == y).sum()}/{len(y)}")

    if not args.skip_heldout:
        pred = heldout_predictions(X, y, groups)
        lo, hi = bootstrap_interval(y, pred, groups)
        per_cat = ", ".join(f"{CATEGORIES[k]} {int((pred[y == k] == k).sum())}/{int((y == k).sum())}"
                            for k in (1, 2, 3, 0))
        print(f"held-out balanced accuracy {100 * balanced_accuracy(y, pred):.1f} % "
              f"(95 % interval {100 * lo:.0f}-{100 * hi:.0f}); {per_cat}")

    fig = draw(run, X, y, model)
    fig.savefig(args.out.with_suffix(".png"), dpi=600)
    fig.savefig(args.out.with_suffix(".pdf"))
    print(f"saved {args.out.with_suffix('.png')} and {args.out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
