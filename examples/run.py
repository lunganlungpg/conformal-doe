"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np
from scipy import stats

import conformaldoe as C

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])
REP = 50 if QUICK else 4000

LAWS = {
    "normal": lambda rng, n: rng.normal(size=n),
    "heavy tails (t, 3 df)": lambda rng, n: rng.standard_t(3, n) / np.sqrt(3),
    "skewed (lognormal)": lambda rng, n: (rng.lognormal(0, 1, n) - np.exp(0.5)) / 2.161,
    "two kinds of sites": lambda rng, n: (
        np.where(rng.random(n) < 0.12, 3.0, 0) + 0.3 * rng.normal(size=n)
    ),
}


def t_prediction(D, alpha):
    n = len(D)
    h = stats.t.ppf(1 - alpha / 2, n - 1) * D.std(ddof=1) * np.sqrt(1 + 1 / n)
    return C.Interval(D.mean() - h, D.mean() + h, 1 - alpha)


def t_confidence(D, alpha):
    n = len(D)
    h = stats.t.ppf(1 - alpha / 2, n - 1) * D.std(ddof=1) / np.sqrt(n)
    return C.Interval(D.mean() - h, D.mean() + h, 1 - alpha)


def prediction():
    """Example 1: the difference between two varieties at the next site."""
    rng, rows = np.random.default_rng(1), []
    for law, draw in LAWS.items():
        for n in (10, 20, 40):
            hit, width = np.zeros(2), [[], []]
            for _ in range(REP):
                x = 1 + draw(rng, n + 1)
                for j, i in enumerate((C.new_block(x[:-1]), t_prediction(x[:-1], 0.1))):
                    hit[j] += x[-1] in i
                    width[j].append(i.width)
            rows.append(
                dict(site_effects=law, sites=n, conformal=float(hit[0] / REP), normal_theory=float(hit[1] / REP),
                     width_conformal=float(np.median(width[0])), width_normal=float(np.median(width[1])))
            )  # fmt: skip
    fs.table("next_site", rows, 3)


def effects():
    """Example 2: the average effect itself."""
    rng, rows = np.random.default_rng(2), []
    laws = {
        "normal": lambda n: rng.normal(size=n),
        "heavy tails (t, 2 df)": lambda n: rng.standard_t(2, n),
        "one wild block in ten": lambda n: (
            rng.normal(size=n) * np.where(rng.random(n) < 0.1, 10, 1)
        ),
    }
    for law, draw in laws.items():
        for n in (6, 12):
            hit, width = np.zeros(2), [[], []]
            for _ in range(REP):
                D = 1 + draw(n)
                for j, i in enumerate((C.effect_interval(D), t_confidence(D, 0.05))):
                    hit[j] += 1.0 in i
                    width[j].append(i.width)
            rows.append(
                dict(errors=law, blocks=n, sign_flip=float(hit[0] / REP), t_interval=float(hit[1] / REP),
                     width_sign_flip=float(np.median(width[0])), width_t=float(np.median(width[1])))
            )  # fmt: skip
    fs.table("effect", rows, 3)


def two_questions(ax):
    """Prediction and confidence answer different questions."""
    rng = np.random.default_rng(3)
    ns = [10, 15, 20, 40] if QUICK else [10, 14, 20, 30, 45, 70, 100, 150]
    pred, conf = [], []
    for n in ns:
        x = rng.normal(size=(40 if QUICK else 400, n))
        pred.append(np.median([C.new_block(d).width for d in x]))
        conf.append(
            np.median([C.effect_interval(d, 0.1, draws=1999, rng=rng).width for d in x[:100]])
        )
    ax.plot(ns, pred, "o-", color=fs.BLUE, ms=5, label="next site (conformal)")
    ax.plot(ns, conf, "o-", color=fs.ORANGE, ms=5, label="average effect (sign flips)")
    ax.set(xlabel="sites", ylabel="median width of the 90 % interval", ylim=(0, None))
    ax.legend(loc="center right")


def sites(ax):
    """Example 3: one plot at a new site, when plots of one site are alike."""
    rng, rows = np.random.default_rng(4), []
    numbers = [3, 5, 10, 19, 40, 80]
    for k in numbers:
        hit = np.zeros(2)
        for _ in range(REP):
            s = np.sqrt(0.75) * rng.normal(size=k + 1)
            Y = s[:, None] + 0.5 * rng.normal(size=(k + 1, 8))
            g = list(Y[:-1])
            hit += [Y[-1, 0] in C.new_plot(g), Y[-1, 0] in C.pooled_plots(g)]
        finite = np.isfinite(C.new_plot(g).width)
        rows.append(
            dict(sites=k, pooled=float(hit[1] / REP), by_site=float(hit[0] / REP) if finite else "no finite interval")
        )  # fmt: skip
    fs.table("new_plot", rows, 3)
    ax.plot(
        numbers, [r["pooled"] for r in rows], "o-", color=fs.ORANGE, ms=5, label="all plots pooled"
    )
    ax.plot(
        numbers[3:],
        [r["by_site"] for r in rows[3:]],
        "o-",
        color=fs.BLUE,
        ms=5,
        label="sites weighted (valid)",
    )
    ax.axhline(0.9, color=fs.GREY, ls="--", lw=1.2)
    ax.set(xscale="log", xticks=numbers, xlabel="sites (8 plots each)",
           ylabel="coverage of the 90 % interval", ylim=(0.6, 1.02))  # fmt: skip
    ax.set_xticklabels(numbers)
    ax.minorticks_off()
    ax.legend(loc="lower right")


def uneven_field(ax):
    """Example 4: noise that grows from the left to the right of the field."""
    rng = np.random.default_rng(5)
    rows_, cols = 10, 20
    xy = np.argwhere(np.ones((rows_, cols)))
    sd = 0.4 + 1.6 * xy[:, 1] / (cols - 1)
    cover = {None: np.zeros(cols), 3.0: np.zeros(cols)}
    count = np.zeros(cols)
    width = {None: [[] for _ in range(cols)], 3.0: [[] for _ in range(cols)]}
    for _ in range(20 if QUICK else 6000):
        trend = np.sin(xy[:, 0] / 3 + rng.uniform(0, 6)) + np.cos(xy[:, 1] / 4 + rng.uniform(0, 6))
        y = trend + sd * rng.normal(size=len(sd))
        i = rng.integers(len(sd))
        count[xy[i, 1]] += 1
        for h in cover:
            j = C.spatial_interval(
                np.delete(xy, i, 0), np.delete(y, i), xy[i], 0.1, h, np.random.default_rng(1)
            )
            cover[h][xy[i, 1]] += y[i] in j
            width[h][xy[i, 1]].append(j.width)
    parts = np.array_split(np.arange(cols), 5)
    rows = [
        dict(columns=f"{p[0] + 1}-{p[-1] + 1}", equal_weights=float(cover[None][p].sum() / max(1, count[p].sum())),
             nearby_plots_count_more=float(cover[3.0][p].sum() / max(1, count[p].sum())),
             **{n: float(np.median(np.concatenate([width[h][c] for c in p])))
                for n, h in (("width_equal", None), ("width_nearby", 3.0))})
        for p in parts
    ]  # fmt: skip
    fs.table("uneven_field", rows, 3)
    x = [np.mean(p) + 1 for p in parts]
    ax.plot(
        x,
        [r["nearby_plots_count_more"] for r in rows],
        "o-",
        color=fs.BLUE,
        ms=5,
        label="nearby plots count more",
    )
    ax.plot(
        x, [r["equal_weights"] for r in rows], "o-", color=fs.ORANGE, ms=5, label="equal weights"
    )
    ax.axhline(0.9, color=fs.GREY, ls="--", lw=1.2)
    ax.set(
        xlabel="field column (noise grows to the right)",
        ylabel="coverage of the 90 % interval",
        ylim=(0.7, 1.02),
    )
    ax.legend(loc="lower left")


if __name__ == "__main__":
    prediction()
    effects()
    fig, ax = fs.plt.subplots(1, 3, figsize=(11.5, 3.4))
    two_questions(ax[0])
    sites(ax[1])
    uneven_field(ax[2])
    fs.save(fig, "coverage")
