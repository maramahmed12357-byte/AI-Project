import time

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ==========================================
# Page setup
# ==========================================
st.set_page_config(
    page_title="Benchmark Functions Explorer",
    page_icon="⛰️",
    layout="wide",
)

# Palette: deep-sea survey colors.
# Teal = Genetic Algorithm, coral = Memetic Algorithm, amber = the global minimum.
BG = "#0B1620"
SURFACE = "#12232F"
BORDER = "#1F3A4A"
TEXT = "#E6EEF2"
MUTED = "#8CA3B0"
TEAL = "#2EC4B6"
CORAL = "#FF7A59"
AMBER = "#FFB703"
ALGO_COLOR = {"GA": TEAL, "MA": CORAL}
ALGO_NAME = {"GA": "Genetic Algorithm", "MA": "Memetic Algorithm"}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Inter', sans-serif;
    }}
    .stApp {{ background: {BG}; }}
    h1, h2, h3, h4 {{ font-family: 'Sora', sans-serif !important; letter-spacing: -0.01em; }}
    .block-container {{ padding-top: 2.2rem; max-width: 1400px; }}

    .hero {{
        padding: 1.6rem 1.8rem;
        border: 1px solid {BORDER};
        border-left: 5px solid {TEAL};
        border-radius: 10px;
        background: linear-gradient(135deg, {SURFACE} 0%, {BG} 100%);
        margin-bottom: 1.4rem;
    }}
    .hero h1 {{ margin: 0 0 .35rem 0; font-size: 2.1rem; color: {TEXT}; }}
    .hero p {{ margin: 0; color: {MUTED}; font-size: 1.02rem; max-width: 75ch; }}

    .chip {{
        display: inline-block;
        padding: .2rem .7rem;
        margin: 0 .4rem .4rem 0;
        border-radius: 999px;
        border: 1px solid {BORDER};
        background: {SURFACE};
        color: {TEXT};
        font-size: .85rem;
    }}
    .chip.accent {{ border-color: {TEAL}; color: {TEAL}; }}

    .verdict {{
        padding: 1rem 1.3rem;
        border: 1px solid {BORDER};
        border-radius: 10px;
        background: {SURFACE};
        margin: .4rem 0 1rem 0;
        font-size: 1.05rem;
        color: {TEXT};
    }}
    .verdict b {{ font-family: 'Sora', sans-serif; }}

    div[data-testid="stMetric"] {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: .8rem 1rem;
    }}
    div[data-testid="stMetricLabel"] p {{ color: {MUTED}; }}
    div[data-testid="stMetricValue"] {{ font-family: 'Sora', sans-serif; color: {TEXT}; }}

    button[data-baseweb="tab"] {{ font-family: 'Sora', sans-serif; font-weight: 600; }}
    button[data-baseweb="tab"][aria-selected="true"] {{ color: {TEAL}; }}
    div[data-baseweb="tab-highlight"] {{ background-color: {TEAL}; }}

    div[data-testid="stTable"] table, div[data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 8px;
    }}
    div[data-testid="stTable"] th {{ background: {SURFACE}; color: {TEAL}; }}
    hr {{ border-color: {BORDER}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("ab", {})      # per-function GA vs MA results
st.session_state.setdefault("all", None)   # all-functions benchmark results


# ==========================================
# 1. Optimization functions
# ==========================================
def sphere(x):
    return np.sum(x ** 2)


def rastrigin(x):
    d = len(x)
    return 10 * d + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


def ackley(x):
    d = len(x)
    sum1 = np.sum(x ** 2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    term1 = -20 * np.exp(-0.2 * np.sqrt(sum1 / d))
    term2 = -np.exp(sum2 / d)
    return term1 + term2 + 20 + np.e


def rosenbrock(x):
    return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2)


def griewank(x):
    d = len(x)
    sum_part = np.sum(x ** 2) / 4000
    indices = np.arange(1, d + 1)
    product_part = np.prod(np.cos(x / np.sqrt(indices)))
    return 1 + sum_part - product_part


# Search bounds match the project notebook.
FUNCTIONS = {
    "Sphere": {
        "func": sphere,
        "bounds": (-5.12, 5.12),
        "opt_xy": (0.0, 0.0),
        "opt_value": 0.0,
        "opt_point": "(0, 0)",
        "opt_val": "0.0",
        "modality": "Unimodal",
        "convexity": "Convex",
        "description": "A smooth bowl with a single minimum. The easiest test for any optimizer.",
        "formula": r"f(x) = \sum_{i=1}^{d} x_i^2",
    },
    "Rastrigin": {
        "func": rastrigin,
        "bounds": (-5.12, 5.12),
        "opt_xy": (0.0, 0.0),
        "opt_value": 0.0,
        "opt_point": "(0, 0)",
        "opt_val": "0.0",
        "modality": "Multimodal",
        "convexity": "Non-convex",
        "description": "A regular grid of local minima that traps greedy search methods.",
        "formula": r"f(x) = 10d + \sum_{i=1}^{d} \left[ x_i^2 - 10\cos(2\pi x_i) \right]",
    },
    "Ackley": {
        "func": ackley,
        "bounds": (-5.0, 5.0),
        "opt_xy": (0.0, 0.0),
        "opt_value": 0.0,
        "opt_point": "(0, 0)",
        "opt_val": "0.0",
        "modality": "Multimodal",
        "convexity": "Non-convex",
        "description": "A nearly flat outer region with a deep, narrow hole at the center.",
        "formula": r"f(x) = -20\exp\left(-0.2\sqrt{\frac{1}{d}\sum x_i^2}\right) - \exp\left(\frac{1}{d}\sum \cos(2\pi x_i)\right) + 20 + e",
    },
    "Rosenbrock": {
        "func": rosenbrock,
        "bounds": (-2.0, 2.0),
        "opt_xy": (1.0, 1.0),
        "opt_value": 0.0,
        "opt_point": "(1, 1)",
        "opt_val": "0.0",
        "modality": "Unimodal (narrow valley)",
        "convexity": "Non-convex",
        "description": "A curved, narrow valley. Easy to find, slow to follow to the minimum.",
        "formula": r"f(x) = \sum_{i=1}^{d-1} \left[ 100(x_{i+1} - x_i^2)^2 + (x_i - 1)^2 \right]",
    },
    "Griewank": {
        "func": griewank,
        "bounds": (-10.0, 10.0),
        "opt_xy": (0.0, 0.0),
        "opt_value": 0.0,
        "opt_point": "(0, 0)",
        "opt_val": "0.0",
        "modality": "Multimodal",
        "convexity": "Non-convex",
        "description": "Many shallow local minima that fade out as the search range grows.",
        "formula": r"f(x) = 1 + \frac{1}{4000}\sum_{i=1}^{d} x_i^2 - \prod_{i=1}^{d} \cos\left(\frac{x_i}{\sqrt{i}}\right)",
    },
}

COLORMAPS = ["viridis", "plasma", "inferno", "magma", "cividis", "ocean", "terrain"]


# ==========================================
# 1b. Evolutionary algorithms (operators follow the project notebook)
# ==========================================
SELECTIONS = ["Tournament", "Roulette wheel", "Rank"]
CROSSOVERS = ["Arithmetic", "BLX-alpha", "SBX"]
MUTATIONS = ["Gaussian", "Uniform"]
SURVIVORS = ["Elitist", "Generational"]

# Best GA configuration per function, found by the notebook's automatic tuning.
GA_BEST = {
    "Sphere": ("Tournament", "Arithmetic", "Gaussian", "Generational"),
    "Rastrigin": ("Rank", "Arithmetic", "Gaussian", "Generational"),
    "Ackley": ("Tournament", "Arithmetic", "Gaussian", "Generational"),
    "Rosenbrock": ("Tournament", "Arithmetic", "Gaussian", "Generational"),
    "Griewank": ("Tournament", "Arithmetic", "Gaussian", "Generational"),
}
# The notebook's MA uses its default operators.
MA_DEFAULT = ("Tournament", "Arithmetic", "Gaussian", "Elitist")

# Final results printed by the notebook (740,000 evaluations per run, 5 runs, 10 dimensions).
NOTEBOOK_REF = {
    "Sphere": (1.186841e-07, 1.435478e-07),
    "Rastrigin": (1.648340e-01, 3.057973e-05),
    "Ackley": (3.414121e-04, 5.042039e-04),
    "Rosenbrock": (5.878462, 1.249035),
    "Griewank": (1.302778e-08, 4.774929e-02),
}

TIE_TOL = 1e-6  # differences below this are treated as a tie


def default_cfg(algo, func_name):
    sel, cx, mut, surv = GA_BEST[func_name] if algo == "GA" else MA_DEFAULT
    return {
        "pop": 300 if algo == "GA" else 50,
        "cx_rate": 0.9, "mut_rate": 0.1, "elitism": 2,
        "sel": sel, "cx": cx, "mut": mut, "surv": surv,
        "ls": 0 if algo == "GA" else 20,
    }


def make_selector(pop, fit, method, rng):
    n = len(pop)
    if method == "Tournament":
        def select():
            idx = rng.choice(n, size=min(3, n), replace=False)
            return pop[idx[np.argmin(fit[idx])]].copy()
    elif method == "Roulette wheel":
        w = fit.max() - fit + 1e-10
        p = w / w.sum()

        def select():
            return pop[rng.choice(n, p=p)].copy()
    else:  # Rank
        ranks = np.empty(n)
        ranks[np.argsort(fit)] = np.arange(n, 0, -1)
        p = ranks / ranks.sum()

        def select():
            return pop[rng.choice(n, p=p)].copy()
    return select


def crossover(p1, p2, method, rate, lo, hi, rng):
    if rng.random() > rate:
        return p1.copy(), p2.copy()
    if method == "Arithmetic":
        a = rng.random()
        c1 = a * p1 + (1 - a) * p2
        c2 = a * p2 + (1 - a) * p1
    elif method == "BLX-alpha":
        d = np.abs(p1 - p2)
        low = np.minimum(p1, p2) - 0.5 * d
        up = np.maximum(p1, p2) + 0.5 * d
        c1 = rng.uniform(low, up)
        c2 = rng.uniform(low, up)
    else:  # SBX
        eta = 20
        u = rng.random(p1.shape)
        beta = np.where(u <= 0.5,
                        (2 * u) ** (1 / (eta + 1)),
                        (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
        c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
        c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return np.clip(c1, lo, hi), np.clip(c2, lo, hi)


def mutate(ind, method, rate, lo, hi, rng):
    out = ind.copy()
    mask = rng.random(ind.shape) < rate
    if method == "Gaussian":
        out[mask] += rng.normal(0, 0.5, mask.sum())
    else:
        out[mask] = rng.uniform(lo, hi, mask.sum())
    return np.clip(out, lo, hi)


def local_search(ind, fit0, f, lo, hi, steps, rng):
    """Simple hill climbing with a shrinking step size (as in the notebook)."""
    best, best_fit = ind.copy(), fit0
    step = 0.05 * (hi - lo)
    for _ in range(steps):
        cand = np.clip(best + rng.normal(0, step, len(best)), lo, hi)
        cand_fit = f(cand)
        if cand_fit < best_fit:
            best, best_fit = cand, cand_fit
        step *= 0.7
    return best, best_fit


def run_ea(func, dims, lo, hi, cfg, budget, seed=None):
    """Genetic Algorithm (cfg['ls'] == 0) or Memetic Algorithm (cfg['ls'] > 0)."""
    rng = np.random.default_rng(seed)
    counter = {"n": 0}

    def f(x):
        counter["n"] += 1
        return func(x)

    pop_size, elitism = cfg["pop"], cfg["elitism"]
    ls_steps, surv = cfg["ls"], cfg["surv"]

    pop = rng.uniform(lo, hi, (pop_size, dims))
    fit = np.array([f(x) for x in pop])

    n_off = pop_size if surv == "Elitist" else pop_size - elitism
    gen_cost = n_off * (1 + ls_steps)

    best_hist, eval_hist, trail = [], [], []
    b = int(np.argmin(fit))
    best_hist.append(fit[b]); eval_hist.append(counter["n"]); trail.append(pop[b].copy())

    while counter["n"] + gen_cost <= budget:
        select = make_selector(pop, fit, cfg["sel"], rng)
        children, child_fit = [], []
        while len(children) < n_off:
            c1, c2 = crossover(select(), select(), cfg["cx"], cfg["cx_rate"], lo, hi, rng)
            for c in (c1, c2):
                if len(children) >= n_off:
                    break
                c = mutate(c, cfg["mut"], cfg["mut_rate"], lo, hi, rng)
                cf = f(c)
                if ls_steps > 0:
                    c, cf = local_search(c, cf, f, lo, hi, ls_steps, rng)
                children.append(c)
                child_fit.append(cf)
        children = np.array(children)
        child_fit = np.array(child_fit)

        if surv == "Elitist":
            all_pop = np.vstack((pop, children))
            all_fit = np.concatenate((fit, child_fit))
            keep = np.argsort(all_fit)[:pop_size]
            pop, fit = all_pop[keep], all_fit[keep]
        else:
            order = np.argsort(fit)[:elitism]
            pop = np.vstack((pop[order], children))
            fit = np.concatenate((fit[order], child_fit))

        b = int(np.argmin(fit))
        best_hist.append(fit[b]); eval_hist.append(counter["n"]); trail.append(pop[b].copy())

    b = int(np.argmin(fit))
    return {
        "best_x": pop[b].copy(),
        "best_f": float(fit[b]),
        "history": np.minimum.accumulate(np.array(best_hist)),
        "evals": np.array(eval_hist),
        "trail": np.array(trail),
        "population": pop,
        "n_evals": counter["n"],
    }


def run_pair(func_name, dims, budget, runs, seed, cfgs, progress=None, label=""):
    """Run GA and MA `runs` times each, with matching seeds, and return all results."""
    lo, hi = FUNCTIONS[func_name]["bounds"]
    func = FUNCTIONS[func_name]["func"]
    out = {"GA": [], "MA": []}
    for r in range(runs):
        for algo in ("GA", "MA"):
            out[algo].append(run_ea(func, dims, lo, hi, cfgs[algo], budget, seed=int(seed) * 1000 + r))
            if progress:
                progress(f"{label}{algo} run {r + 1}/{runs}")
    return out


def run_viz(func_name, budget, seed, cfgs):
    """One 2D run per algorithm, used to draw the search on the landscape."""
    lo, hi = FUNCTIONS[func_name]["bounds"]
    func = FUNCTIONS[func_name]["func"]
    return {a: run_ea(func, 2, lo, hi, cfgs[a], min(budget, 10_000), seed=int(seed) * 7 + 3)
            for a in ("GA", "MA")}


# ==========================================
# 2. Result helpers
# ==========================================
def finals(runs, algo):
    return np.array([r["best_f"] for r in runs[algo]])


def winner_of(ga_mean, ma_mean):
    if abs(ga_mean - ma_mean) < TIE_TOL:
        return "Tie"
    return "MA" if ma_mean < ga_mean else "GA"


def get_means(func_name):
    ab = st.session_state["ab"].get(func_name)
    runs = ab["runs"] if ab else None
    if runs is None and st.session_state["all"]:
        runs = st.session_state["all"]["runs"].get(func_name)
    if not runs:
        return None
    return finals(runs, "GA").mean(), finals(runs, "MA").mean()


def optimum_vector(func_name, dims):
    return np.full(dims, 1.0 if func_name == "Rosenbrock" else 0.0)


def stack_curves(runs, budget, n=200):
    grid = np.linspace(0, budget, n)
    rows = []
    for r in runs:
        idx = np.clip(np.searchsorted(r["evals"], grid, side="right") - 1, 0, None)
        rows.append(r["history"][idx])
    return grid, np.array(rows)


def verdict_html(func_name, ga_runs_f, ma_runs_f):
    ga, ma = ga_runs_f.mean(), ma_runs_f.mean()
    win = winner_of(ga, ma)
    if win == "Tie":
        color, head = AMBER, "Tie in practice"
        body = (f"Both algorithms reach the minimum on {func_name} "
                f"(mean best fitness: GA {ga:.3g}, MA {ma:.3g}).")
    else:
        color = ALGO_COLOR[win]
        lo_v, hi_v = (ma, ga) if win == "MA" else (ga, ma)
        ratio = hi_v / max(lo_v, 1e-16)
        loser = "GA" if win == "MA" else "MA"
        head = f"{ALGO_NAME[win]} wins on {func_name}"
        body = (f"Its mean best fitness is {lo_v:.3g}, against {hi_v:.3g} for the {ALGO_NAME[loser]} "
                f"({ratio:,.3g}x lower).")
    wins_ga = int(np.sum(ga_runs_f < ma_runs_f))
    wins_ma = int(np.sum(ma_runs_f < ga_runs_f))
    return (f'<div class="verdict" style="border-left:5px solid {color}">'
            f'<b style="color:{color}">{head}.</b> {body} '
            f'Run-by-run: GA {wins_ga}, MA {wins_ma}, ties {len(ga_runs_f) - wins_ga - wins_ma}.</div>')


# ==========================================
# 3. Plot helpers (all drawn in the dark theme)
# ==========================================
@st.cache_data
def compute_surface(func_name, lower, upper, points=80):
    func = FUNCTIONS[func_name]["func"]
    x = np.linspace(lower, upper, points)
    y = np.linspace(lower, upper, points)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = func(np.array([X[i, j], Y[i, j]]))
    return X, Y, Z


def style_axes(ax):
    ax.tick_params(colors=MUTED, labelsize=8)
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_color(MUTED)
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)


def style_legend(ax, **kw):
    leg = ax.legend(facecolor=SURFACE, edgecolor=BORDER, fontsize=8, **kw)
    for t in leg.get_texts():
        t.set_color(TEXT)
    return leg


OUTLINE = [pe.withStroke(linewidth=3.2, foreground=BG)]


def draw_overlays_2d(ax, overlays):
    for ov in overlays:
        pop, trail, best, c = ov["pop"], ov["trail"], ov["best"], ov["color"]
        ax.scatter(pop[:, 0], pop[:, 1], s=14, color=c, edgecolor="white",
                   linewidth=0.4, alpha=0.8, zorder=6)
        ax.plot(trail[:, 0], trail[:, 1], color=c, linewidth=1.8, zorder=7,
                path_effects=OUTLINE, label=f"{ov['label']} best-so-far path")
        ax.scatter([trail[0, 0]], [trail[0, 1]], color=c, s=36, edgecolor="white",
                   linewidth=0.8, zorder=8)
        ax.scatter([best[0]], [best[1]], marker="D", s=70, color=c, edgecolor="white",
                   linewidth=1.2, zorder=9, label=f"{ov['label']} best found")


def plot_3d_surface(func_name, X, Y, Z, title, cmap="viridis", overlays=None):
    func = FUNCTIONS[func_name]["func"]
    fig = plt.figure(figsize=(6.4, 4.8), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG)
    surf = ax.plot_surface(X, Y, Z, cmap=cmap, edgecolor="none", alpha=0.92)

    lift = 0.02 * (Z.max() - Z.min())
    ox, oy = FUNCTIONS[func_name]["opt_xy"]
    if X.min() <= ox <= X.max() and Y.min() <= oy <= Y.max():
        oz = func(np.array([ox, oy]))
        ax.scatter([ox], [oy], [oz + lift], color=AMBER, s=60, depthshade=False,
                   edgecolor=BG, linewidth=1, label="Global minimum", zorder=10)
    for ov in overlays or []:
        t = ov["trail"]
        zt = np.array([func(p) for p in t]) + lift
        ax.plot(t[:, 0], t[:, 1], zt, color=ov["color"], linewidth=2, zorder=11)
        bz = func(ov["best"]) + lift
        ax.scatter([ov["best"][0]], [ov["best"][1]], [bz], marker="D", s=50,
                   color=ov["color"], edgecolor="white", depthshade=False,
                   label=f"{ov['label']} best found", zorder=12)
    if ax.get_legend_handles_labels()[0]:
        style_legend(ax, loc="upper left")

    cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=14, pad=0.08)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.outline.set_edgecolor(BORDER)

    ax.set_title(title, fontsize=12, fontweight="bold", color=TEXT, pad=10)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("f(X, Y)", color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.07, 0.14, 0.18, 1.0))
        axis._axinfo["grid"]["color"] = BORDER
        axis.label.set_color(MUTED)
    plt.tight_layout()
    return fig


def plot_contour(func_name, X, Y, Z, title, cmap="viridis", overlays=None, figsize=(5.2, 4.8)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG)
    style_axes(ax)
    cs = ax.contourf(X, Y, Z, levels=30, cmap=cmap)
    ax.contour(X, Y, Z, levels=12, colors="white", linewidths=0.25, alpha=0.35)

    ox, oy = FUNCTIONS[func_name]["opt_xy"]
    if X.min() <= ox <= X.max() and Y.min() <= oy <= Y.max():
        ax.scatter([ox], [oy], marker="*", s=240, color=AMBER, edgecolor=BG,
                   linewidth=1, label="Global minimum", zorder=10)
    if overlays:
        draw_overlays_2d(ax, overlays)
    if ax.get_legend_handles_labels()[0]:
        style_legend(ax, loc="upper right")

    cbar = fig.colorbar(cs, ax=ax)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.outline.set_edgecolor(BORDER)
    ax.set_title(title, fontsize=12, fontweight="bold", color=TEXT)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    plt.tight_layout()
    return fig


def plot_convergence(curves, title, xlabel):
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=BG)
    style_axes(ax)
    for label, color, x, mean, low, high in curves:
        ax.plot(x, np.maximum(mean, 1e-16), color=color, linewidth=2.2, label=label)
        if low is not None:
            ax.fill_between(x, np.maximum(low, 1e-16), np.maximum(high, 1e-16),
                            color=color, alpha=0.18, linewidth=0)
    ax.set_yscale("log")
    ax.grid(True, color=BORDER, alpha=0.6, linewidth=0.6)
    ax.set_title(title, fontsize=12, fontweight="bold", color=TEXT)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Best fitness (log scale)")
    style_legend(ax)
    plt.tight_layout()
    return fig


def plot_spread(ga_f, ma_f):
    fig, ax = plt.subplots(figsize=(4.6, 4.2), facecolor=BG)
    style_axes(ax)
    data = [np.maximum(ga_f, 1e-16), np.maximum(ma_f, 1e-16)]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
    for patch, key in zip(bp["boxes"], ("GA", "MA")):
        patch.set(facecolor=ALGO_COLOR[key], alpha=0.35, edgecolor=ALGO_COLOR[key])
    for part in ("whiskers", "caps"):
        for line, key in zip(bp[part], ("GA", "GA", "MA", "MA")):
            line.set_color(ALGO_COLOR[key])
    for med, key in zip(bp["medians"], ("GA", "MA")):
        med.set_color("white")
    rng = np.random.default_rng(0)
    for i, (vals, key) in enumerate(zip(data, ("GA", "MA")), start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, color=ALGO_COLOR[key],
                   edgecolor="white", linewidth=0.6, s=36, zorder=5)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["GA", "MA"], color=TEXT)
    ax.set_yscale("log")
    ax.grid(True, axis="y", color=BORDER, alpha=0.6, linewidth=0.6)
    ax.set_ylabel("Final best fitness (log scale)")
    ax.set_title("Spread across runs", fontsize=12, fontweight="bold", color=TEXT)
    plt.tight_layout()
    return fig


def plot_genes(func_name, ga_best, ma_best):
    dims = len(ga_best)
    idx = np.arange(1, dims + 1)
    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor=BG)
    style_axes(ax)
    ax.bar(idx - 0.2, ga_best, width=0.4, color=TEAL, label="GA best solution")
    ax.bar(idx + 0.2, ma_best, width=0.4, color=CORAL, label="MA best solution")
    opt = optimum_vector(func_name, dims)
    ax.scatter(idx, opt, marker="_", s=420, color=AMBER, linewidth=2.5, zorder=5,
               label="Global optimum")
    ax.axhline(0, color=BORDER, linewidth=1)
    ax.set_xticks(idx)
    ax.set_xlabel("Gene (dimension)")
    ax.set_ylabel("Value")
    ax.set_title("Best solutions vs the global optimum", fontsize=12, fontweight="bold", color=TEXT)
    style_legend(ax, loc="best")
    plt.tight_layout()
    return fig


def plot_scoreboard(df):
    names = list(df.index)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.6, 4.6), facecolor=BG)
    style_axes(ax)
    for off, algo in ((-0.2, "GA"), (0.2, "MA")):
        mean = np.maximum(df[f"{algo} mean"].values, 1e-16)
        std = df[f"{algo} std"].values
        err_low = np.minimum(std, mean * 0.95)
        ax.bar(x + off, mean, width=0.4, color=ALGO_COLOR[algo], label=ALGO_NAME[algo],
               yerr=[err_low, std], ecolor="white", capsize=3, error_kw={"linewidth": 1})
    for i, name in enumerate(names):
        w = df.loc[name, "Winner"]
        if w in ("GA", "MA"):
            top = max(df.loc[name, "GA mean"], df.loc[name, "MA mean"], 1e-16)
            off = -0.2 if w == "GA" else 0.2
            lo_mean = df.loc[name, f"{w} mean"]
            ax.annotate("winner", (i + off, max(lo_mean, 1e-16)), xytext=(0, 14),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=ALGO_COLOR[w], fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names, color=TEXT)
    ax.grid(True, axis="y", color=BORDER, alpha=0.6, linewidth=0.6)
    ax.set_ylabel("Mean best fitness (log scale)")
    ax.set_title("Final result per function", fontsize=12, fontweight="bold", color=TEXT)
    style_legend(ax)
    plt.tight_layout()
    return fig


def plot_small_multiples(all_runs, budget, table):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), facecolor=BG, sharex=True)
    axes = axes.ravel()
    for ax, name in zip(axes, FUNCTIONS):
        style_axes(ax)
        runs = all_runs[name]
        for algo in ("GA", "MA"):
            grid, s = stack_curves(runs[algo], budget)
            ax.plot(grid, np.maximum(s.mean(axis=0), 1e-16), color=ALGO_COLOR[algo], linewidth=2)
            ax.fill_between(grid, np.maximum(s.min(axis=0), 1e-16), np.maximum(s.max(axis=0), 1e-16),
                            color=ALGO_COLOR[algo], alpha=0.15, linewidth=0)
        ax.set_yscale("log")
        ax.grid(True, color=BORDER, alpha=0.5, linewidth=0.5)
        w = table.loc[name, "Winner"]
        ax.set_title(f"{name}  ({'tie' if w == 'Tie' else w + ' wins'})", fontsize=10,
                     fontweight="bold", color=ALGO_COLOR.get(w, AMBER))
    last = axes[5]
    last.axis("off")
    ga_w = int((table["Winner"] == "GA").sum())
    ma_w = int((table["Winner"] == "MA").sum())
    ties = int((table["Winner"] == "Tie").sum())
    last.text(0.5, 0.62, f"GA  {ga_w}", ha="center", color=TEAL, fontsize=22, fontweight="bold")
    last.text(0.5, 0.38, f"MA  {ma_w}", ha="center", color=CORAL, fontsize=22, fontweight="bold")
    last.text(0.5, 0.14, f"ties  {ties}", ha="center", color=AMBER, fontsize=13)
    last.text(0.5, 0.88, "Functions won", ha="center", color=MUTED, fontsize=11)
    fig.supxlabel("Function evaluations", color=MUTED, fontsize=9)
    fig.suptitle("Convergence on every function (teal = GA, coral = MA)", color=TEXT,
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    return fig


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def parse_point(text):
    return np.array([float(v.strip()) for v in text.split(",") if v.strip() != ""])


def evaluate(func_name, vec):
    if func_name == "Rosenbrock" and len(vec) < 2:
        raise ValueError("Rosenbrock needs at least 2 coordinates.")
    return FUNCTIONS[func_name]["func"](vec)


def chips(info):
    st.markdown(
        f'<span class="chip accent">{info["modality"]}</span>'
        f'<span class="chip">{info["convexity"]}</span>',
        unsafe_allow_html=True,
    )


def overlays_for(func_name):
    ab = st.session_state["ab"].get(func_name)
    if not ab:
        return None
    return [{"label": a, "color": ALGO_COLOR[a], "pop": ab["viz"][a]["population"],
             "trail": ab["viz"][a]["trail"], "best": ab["viz"][a]["best_x"]}
            for a in ("GA", "MA")]


def settings_ui(func_name):
    """Algorithm settings. Defaults follow the notebook and change with the function."""
    with st.expander("Algorithm settings"):
        st.caption("Defaults follow the project notebook. The GA uses the best configuration "
                   "the notebook found for this function.")
        r1, r2, r3 = st.columns(3)
        cx_rate = r1.slider("Crossover rate", 0.0, 1.0, 0.9, 0.05, key="s_cxr")
        mut_rate = r2.slider("Mutation rate", 0.0, 1.0, 0.1, 0.05, key="s_mutr")
        elit = r3.slider("Elitism", 0, 8, 2, key="s_elit",
                         help="Used by generational replacement; elitist replacement already keeps the best.")
        cfgs = {}
        cols = st.columns(2)
        for col, algo in zip(cols, ("GA", "MA")):
            d = default_cfg(algo, func_name)
            with col:
                st.markdown(f"**{ALGO_NAME[algo]}**")
                k = f"{algo}_{func_name}"
                pop = st.slider("Population", 10, 400, d["pop"], 10, key=f"pop_{k}")
                sel = st.selectbox("Selection", SELECTIONS, index=SELECTIONS.index(d["sel"]), key=f"sel_{k}")
                cx = st.selectbox("Crossover", CROSSOVERS, index=CROSSOVERS.index(d["cx"]), key=f"cx_{k}")
                mut = st.selectbox("Mutation", MUTATIONS, index=MUTATIONS.index(d["mut"]), key=f"mut_{k}")
                surv = st.selectbox("Survivor selection", SURVIVORS, index=SURVIVORS.index(d["surv"]), key=f"surv_{k}")
                ls = 0
                if algo == "MA":
                    ls = st.slider("Local search steps", 1, 50, d["ls"], key=f"ls_{k}")
                cfgs[algo] = {"pop": pop, "cx_rate": cx_rate, "mut_rate": mut_rate,
                              "elitism": min(elit, pop - 2), "sel": sel, "cx": cx,
                              "mut": mut, "surv": surv, "ls": ls}
    return cfgs


# ==========================================
# 4. Tabs
# ==========================================
def render_single():
    col_ctrl, col_plot = st.columns([1, 2.6], gap="large")

    with col_ctrl:
        st.subheader("Settings")
        selected_func = st.selectbox("Function", list(FUNCTIONS.keys()), key="single_select")
        info = FUNCTIONS[selected_func]
        chips(info)
        st.caption(info["description"])

        default_low, default_high = info["bounds"]
        c1, c2 = st.columns(2)
        lower_bound = c1.number_input("Lower bound", value=float(default_low), step=0.5)
        upper_bound = c2.number_input("Upper bound", value=float(default_high), step=0.5)

        cmap_choice = st.selectbox("Colormap", COLORMAPS)
        resolution = st.slider("Grid resolution", min_value=40, max_value=120, value=80, step=10)

        has_results = selected_func in st.session_state["ab"]
        show_ov = st.toggle("Show GA and MA search results", value=has_results, disabled=not has_results,
                            help="Overlays the search paths from the GA vs MA tab on both plots.")
        if not has_results:
            st.caption("Run this function in the GA vs MA tab to overlay the algorithms here.")

        st.divider()
        st.subheader("Evaluate a point")
        point_input = st.text_input("Coordinates, separated by commas", value="0.0, 0.0, 0.0")
        try:
            vec = parse_point(point_input)
            if len(vec) > 0:
                st.success(f"f(x) = {evaluate(selected_func, vec):.6g}")
            else:
                st.warning("Enter at least one number.")
        except ValueError as e:
            if "Rosenbrock" in str(e):
                st.warning(str(e))
            else:
                st.error("Invalid input. Example: 1.5, -2.0")

    with col_plot:
        st.latex(info["formula"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Default domain", f"[{info['bounds'][0]}, {info['bounds'][1]}]")
        m2.metric("Global minimum at", info["opt_point"])
        m3.metric("Minimum value", info["opt_val"])

        means = get_means(selected_func)
        if means is not None:
            w = winner_of(*means)
            r1, r2, r3 = st.columns(3)
            r1.metric("GA mean best fitness", f"{means[0]:.3g}")
            r2.metric("MA mean best fitness", f"{means[1]:.3g}")
            r3.metric("Winner", "Tie" if w == "Tie" else w)

        if lower_bound >= upper_bound:
            st.error("The lower bound must be smaller than the upper bound.")
        else:
            overlays = overlays_for(selected_func) if show_ov else None
            X, Y, Z = compute_surface(selected_func, lower_bound, upper_bound, resolution)
            p1, p2 = st.columns([1.25, 1])
            with p1:
                show_fig(plot_3d_surface(selected_func, X, Y, Z,
                                         f"{selected_func} surface  [{lower_bound}, {upper_bound}]",
                                         cmap_choice, overlays))
            with p2:
                show_fig(plot_contour(selected_func, X, Y, Z, "Contour map (top view)",
                                      cmap_choice, overlays))


def render_function_compare():
    st.subheader("Compare two functions side by side")

    c_f1, c_f2, c_pt = st.columns([1, 1, 1.2])
    with c_f1:
        f1_name = st.selectbox("First function", list(FUNCTIONS.keys()), index=0, key="comp_f1")
    with c_f2:
        f2_name = st.selectbox("Second function", list(FUNCTIONS.keys()), index=1, key="comp_f2")
    with c_pt:
        comp_point_str = st.text_input("Comparison point (x, y, ...)", value="1.0, 1.0", key="comp_pt")

    f1_info, f2_info = FUNCTIONS[f1_name], FUNCTIONS[f2_name]

    def safe_eval(name, text):
        try:
            v = parse_point(text)
            return "Invalid input" if len(v) == 0 else f"{evaluate(name, v):.6g}"
        except Exception:
            return "Invalid input"

    plot_c1, plot_c2 = st.columns(2)
    for col, name, info, cmap in ((plot_c1, f1_name, f1_info, "viridis"), (plot_c2, f2_name, f2_info, "plasma")):
        with col:
            lo, hi = info["bounds"]
            X, Y, Z = compute_surface(name, lo, hi, points=70)
            show_fig(plot_3d_surface(name, X, Y, Z, f"{name}  [{lo}, {hi}]", cmap, overlays_for(name)))

    def algo_rows(name):
        m = get_means(name)
        if m is None:
            return ["Not run yet", "Not run yet", "Not run yet"]
        w = winner_of(*m)
        return [f"{m[0]:.4g}", f"{m[1]:.4g}", "Tie" if w == "Tie" else w]

    st.markdown("### Detailed comparison")
    data = {
        "Metric": ["Default search domain", "Global minimum point", "Global minimum value",
                   "Modality", "Convexity", f"f(x) at ({comp_point_str})",
                   "GA mean best fitness", "MA mean best fitness", "Winner (GA vs MA)"],
    }
    for name, info in ((f1_name, f1_info), (f2_name, f2_info)):
        col = [str(info["bounds"]), info["opt_point"], info["opt_val"], info["modality"],
               info["convexity"], safe_eval(name, comp_point_str)] + algo_rows(name)
        data[name] = col
    if f1_name == f2_name:
        data = {"Metric": data["Metric"], f1_name: data[f1_name]}
    st.table(pd.DataFrame(data).set_index("Metric"))
    st.caption("The last three rows fill in after you run the algorithms in the GA vs MA or All Functions tab.")


def render_ab():
    ctrl, out = st.columns([1, 2.6], gap="large")

    with ctrl:
        st.subheader("Run both algorithms")
        func_name = st.selectbox("Function", list(FUNCTIONS.keys()), key="ab_func")
        info = FUNCTIONS[func_name]
        chips(info)
        st.caption(info["description"])
        dims = st.slider("Dimensions", 2, 30, 10, key="ab_dims")
        budget = st.slider("Evaluation budget per run", 5_000, 100_000, 20_000, step=5_000, key="ab_budget",
                           help="Both algorithms get exactly the same number of function evaluations.")
        runs = st.slider("Independent runs", 2, 10, 3, key="ab_runs")
        seed = st.number_input("Random seed", value=1, step=1, key="ab_seed")
        cfgs = settings_ui(func_name)
        if budget * runs > 300_000:
            st.warning("This run is large and may take a minute.")
        go = st.button("Run GA and MA", type="primary", key="ab_go")

    with out:
        if go:
            bar = st.progress(0.0, text="Starting...")
            total, done = runs * 2 + 2, [0]

            def tick(msg):
                done[0] += 1
                bar.progress(min(done[0] / total, 1.0), text=msg)

            res = run_pair(func_name, dims, budget, runs, seed, cfgs, progress=tick)
            viz = run_viz(func_name, budget, seed, cfgs)
            bar.empty()
            st.session_state["ab"][func_name] = {
                "runs": res, "viz": viz, "dims": dims, "budget": budget, "cfgs": cfgs}

        ab = st.session_state["ab"].get(func_name)
        if ab is None:
            st.info("Pick a function and press Run GA and MA. The plots below are built from the results.")
            return

        runs_d, budget_r, dims_r = ab["runs"], ab["budget"], ab["dims"]
        ga_f, ma_f = finals(runs_d, "GA"), finals(runs_d, "MA")
        st.markdown(f"#### {func_name}, {dims_r} dimensions, {budget_r:,} evaluations per run")
        st.markdown(verdict_html(func_name, ga_f, ma_f), unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("GA mean best", f"{ga_f.mean():.4g}", f"std {ga_f.std():.2g}", delta_color="off")
        m2.metric("MA mean best", f"{ma_f.mean():.4g}", f"std {ma_f.std():.2g}", delta_color="off")
        m3.metric("GA generations (last run)", f"{len(runs_d['GA'][-1]['history']) - 1:,}")
        m4.metric("MA generations (last run)", f"{len(runs_d['MA'][-1]['history']) - 1:,}")

        t_conv, t_land, t_best, t_tab = st.tabs(
            ["Convergence", "Search on the landscape", "Best solutions", "Run table"])

        with t_conv:
            c1, c2 = st.columns([1.5, 1])
            curves = []
            for algo in ("GA", "MA"):
                grid, s = stack_curves(runs_d[algo], budget_r)
                curves.append((ALGO_NAME[algo], ALGO_COLOR[algo], grid,
                               s.mean(axis=0), s.min(axis=0), s.max(axis=0)))
            with c1:
                show_fig(plot_convergence(curves, "Mean convergence (band = min to max)",
                                          "Function evaluations"))
            with c2:
                show_fig(plot_spread(ga_f, ma_f))

        with t_land:
            lo, hi = FUNCTIONS[func_name]["bounds"]
            X, Y, Z = compute_surface(func_name, lo, hi, 80)
            ox, oy = FUNCTIONS[func_name]["opt_xy"]
            l1, l2 = st.columns(2)
            for col, algo in ((l1, "GA"), (l2, "MA")):
                v = ab["viz"][algo]
                dist = float(np.linalg.norm(v["best_x"] - np.array([ox, oy])))
                ov = [{"label": algo, "color": ALGO_COLOR[algo], "pop": v["population"],
                       "trail": v["trail"], "best": v["best_x"]}]
                with col:
                    show_fig(plot_contour(
                        func_name, X, Y, Z,
                        f"{algo}: best f = {v['best_f']:.3g}, distance to optimum {dist:.3g}",
                        "viridis", ov))
            st.caption("Drawn from one extra 2D run per algorithm. Dots are the final population, the line is the "
                       "best solution found so far, and the diamond is where the run ended.")

        with t_best:
            ga_best = runs_d["GA"][int(np.argmin(ga_f))]["best_x"]
            ma_best = runs_d["MA"][int(np.argmin(ma_f))]["best_x"]
            show_fig(plot_genes(func_name, ga_best, ma_best))
            st.caption("Best run of each algorithm. The closer a bar is to the amber mark, the closer that "
                       "gene is to the global optimum.")

        with t_tab:
            winners = ["Tie" if abs(g - m) < TIE_TOL else ("GA" if g < m else "MA")
                       for g, m in zip(ga_f, ma_f)]
            df = pd.DataFrame({"Run": np.arange(1, len(ga_f) + 1), "GA best fitness": ga_f,
                               "MA best fitness": ma_f, "Winner": winners}).set_index("Run")
            st.dataframe(df.style.format({"GA best fitness": "{:.4g}", "MA best fitness": "{:.4g}"}))
            st.download_button("Download results (CSV)", df.to_csv().encode("utf-8"),
                               file_name=f"ga_vs_ma_{func_name.lower()}.csv", mime="text/csv")


def render_all():
    ctrl, out = st.columns([1, 2.6], gap="large")

    with ctrl:
        st.subheader("Benchmark every function")
        st.caption("Runs the GA and the MA on all five functions with the same settings. "
                   "The GA uses the best configuration the notebook found for each function.")
        dims = st.slider("Dimensions", 2, 30, 10, key="all_dims")
        budget = st.slider("Evaluation budget per run", 5_000, 60_000, 15_000, step=5_000, key="all_budget")
        runs = st.slider("Independent runs", 2, 6, 3, key="all_runs")
        seed = st.number_input("Random seed", value=1, step=1, key="all_seed")
        if budget * runs * 5 > 600_000:
            st.warning("This run is large and may take a few minutes.")
        go = st.button("Run all functions", type="primary", key="all_go")

    with out:
        if go:
            bar = st.progress(0.0, text="Starting...")
            total, done = len(FUNCTIONS) * runs * 2, [0]

            def tick(msg):
                done[0] += 1
                bar.progress(min(done[0] / total, 1.0), text=msg)

            all_runs = {}
            for name in FUNCTIONS:
                cfgs = {a: default_cfg(a, name) for a in ("GA", "MA")}
                all_runs[name] = run_pair(name, dims, budget, runs, seed, cfgs,
                                          progress=tick, label=f"{name}: ")
            bar.empty()
            st.session_state["all"] = {"runs": all_runs, "dims": dims, "budget": budget, "n": runs}

        res = st.session_state["all"]
        if res is None:
            st.info("Press Run all functions to see which algorithm wins on each landscape.")
        else:
            all_runs, budget_r = res["runs"], res["budget"]
            rows = []
            for name in FUNCTIONS:
                g, m = finals(all_runs[name], "GA"), finals(all_runs[name], "MA")
                rows.append({"Function": name, "GA mean": g.mean(), "GA std": g.std(),
                             "MA mean": m.mean(), "MA std": m.std(),
                             "Winner": winner_of(g.mean(), m.mean()),
                             "Gap": max(g.mean(), m.mean()) / max(min(g.mean(), m.mean()), 1e-16)})
            table = pd.DataFrame(rows).set_index("Function")

            ga_w = int((table["Winner"] == "GA").sum())
            ma_w = int((table["Winner"] == "MA").sum())
            ties = int((table["Winner"] == "Tie").sum())
            lead = "MA" if ma_w > ga_w else ("GA" if ga_w > ma_w else None)
            color = ALGO_COLOR[lead] if lead else AMBER
            head = f"{ALGO_NAME[lead]} leads" if lead else "Level overall"
            st.markdown(
                f'<div class="verdict" style="border-left:5px solid {color}"><b style="color:{color}">{head}.</b> '
                f'GA wins {ga_w}, MA wins {ma_w}, ties {ties} out of {len(FUNCTIONS)} functions '
                f'({res["dims"]} dimensions, {budget_r:,} evaluations, {res["n"]} runs each).</div>',
                unsafe_allow_html=True)

            show_fig(plot_scoreboard(table))
            show_fig(plot_small_multiples(all_runs, budget_r, table))

            shown = table.copy()
            shown["Gap"] = shown["Gap"].map(lambda v: f"{v:,.3g}x")
            st.dataframe(shown.style.format({"GA mean": "{:.4g}", "GA std": "{:.2g}",
                                             "MA mean": "{:.4g}", "MA std": "{:.2g}"}))
            st.download_button("Download scoreboard (CSV)", table.to_csv().encode("utf-8"),
                               file_name="ga_vs_ma_all_functions.csv", mime="text/csv")

        with st.expander("Reference: the notebook's final results (740,000 evaluations, 5 runs, 10 dimensions)"):
            ref = pd.DataFrame(
                [{"Function": n, "GA mean": g, "MA mean": m, "Winner": winner_of(g, m)}
                 for n, (g, m) in NOTEBOOK_REF.items()]).set_index("Function")
            st.dataframe(ref.style.format({"GA mean": "{:.4e}", "MA mean": "{:.4e}"}))
            st.caption("The app uses a smaller budget so it runs in seconds. Raise the budget to move "
                       "closer to these numbers.")


# ==========================================
# 5. App UI
# ==========================================
st.markdown(
    """
    <div class="hero">
        <h1>Benchmark Functions Explorer</h1>
        <p>Explore the standard test landscapes, then see how a Genetic Algorithm and a Memetic Algorithm
        perform on each one. Every plot is built from the results of your runs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(["Single View", "Function Comparison", "GA vs MA", "All Functions"])
with tab1:
    render_single()
with tab2:
    render_function_compare()
with tab3:
    render_ab()
with tab4:
    render_all()
