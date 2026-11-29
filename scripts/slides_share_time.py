"""Presentation figures (AAU style) for the time-independent probe (``--share time``).

Main result: one probe per layer, shared by every point of the ELF sampling trajectory
(t = 0 ... 0.9 and the decoder step), recovers the token as well as a dedicated probe
per (point, layer). Reads the share-time run and the dedicated per-point runs of the
same objective from results/ and writes slide-sized vector PDFs (+ PNG previews):

  shared_accuracy_{id,ood}       heatmap point x layer: shared-probe rate (%)
  shared_unseen_id               same, only test tokens whose type never occurred in training
  shared_minus_dedicated_{id,ood} heatmap: shared - dedicated (percentage points); bold =
                                 the dedicated rate lies outside the shared probe's 95% CI
  shared_vs_dedicated_lines      rate per layer, shared (solid, 95% CI band) vs dedicated (dashed)
  shared_vs_paper                selected shared probe vs the paper's probes trained the same way
                                 (mean over points, band = min..max over points)
  numbers.csv                    every plotted value, e.g. for pgfplots
  README.txt                     what each figure shows, with suggested captions

From the repository root on AI Cloud (no GPU needed):

  srun --mem=8G --cpus-per-task=2 --time=00:15:00 bash slurm/slides_plots.sh

Options: --metric vocab_top1 (default: true token nearest among the whole T5 vocabulary),
vocab_top5, or all (nearest among the prompt's own tokens, as in the paper);
--points for the line plot; --paper-l2 to add the L2 paper probes; --font-dir with
Barlow-*.ttf (AAU font; else DejaVu Sans).
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokid.plots import _base_grid, _grid, load, load_baseline, trivial_layer0, variant_names  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

AAU = dict(blue="#211A52", sapphire="#007FA3", azure="#008BB2", petroleum="#0E8563", pine="#0E8583",
           orange="#BB5B17", watermelon="#CC445B", coral="#E74B65", hazelnut="#A16547", moss="#97701F",
           gray="#6E6E78", light="#EEEDF4")
INK = "#262626"
# Slide-sized: a 16:9 Beamer frame is 160 x 90 mm; the frame body is about 148 x 62 mm.
FULL_W = 5.6                     # inches (142 mm): \includegraphics[width=\textwidth]
METRIC_TEXT = {"vocab_top1": "Whole-vocabulary top-1", "vocab_top5": "Whole-vocabulary top-5",
               "all": "Prompt-token top-1"}
PAPER = {  # key -> (label, colour, linestyle)
    "paper_mlp_cos": ("paper MLP, cosine", AAU["sapphire"], "-"),
    "paper_linear_cos": ("paper linear, cosine", AAU["petroleum"], "-"),
    "paper_mlp_l2": ("paper MLP, L2", AAU["sapphire"], "--"),
    "paper_linear_l2": ("paper linear, L2", AAU["petroleum"], "--"),
}


def setup_style(font_dir):
    dirs = [font_dir] if font_dir else [Path("fonts"), Path.home() / ".fonts", Path.home() / ".local/share/fonts"]
    for d in dirs:
        for f in sorted(Path(d).glob("Barlow-*.ttf")) if Path(d).is_dir() else []:
            font_manager.fontManager.addfont(str(f))
    family = "Barlow" if any(f.name == "Barlow" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    if family != "Barlow":
        print("note: Barlow not found (pass --font-dir with Barlow-*.ttf); using DejaVu Sans")
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": family, "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": AAU["gray"], "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": AAU["gray"], "ytick.color": AAU["gray"], "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#E3E2EA", "grid.linewidth": 0.6,
        "lines.linewidth": 1.8, "lines.markersize": 3.5,
    })
    return family


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  {out / name}.pdf")


def pretty(name):
    """t0 -> t = 0, t0.3 -> t = 0.3, decoder -> decoder."""
    if name.startswith("t") and name[1:].replace(".", "", 1).isdigit():
        return f"t = {name[1:]}"
    return name


def unseen_field(metric):
    return f"{metric}_unseen" if metric.startswith("vocab") else "unseen_types"


def has(res, key, test, field):
    return field in res["test"].get(key, {}).get(test, {})


def heatmap(values, names, cols, cmap, vmin, vmax, fmt, cbar_label, bold=None, text_dark_below=0.55,
            percent=False):
    V, L = values.shape
    fig, ax = plt.subplots(figsize=(FULL_W, 0.25 * V + 0.65))
    im = ax.imshow(values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    norm = plt.Normalize(vmin, vmax)
    for v in range(V):
        for l in range(L):
            x = values[v, l]
            if np.isnan(x):
                ax.text(l, v, "–", ha="center", va="center", fontsize=7, color=AAU["gray"])
                continue
            light_bg = (norm(x) < text_dark_below) if vmin >= 0 else abs(norm(x) - 0.5) < 0.3
            ax.text(l, v, fmt(x), ha="center", va="center", fontsize=6.8,
                    color=INK if light_bg else "white",
                    fontweight="bold" if bold is not None and bold[v, l] else "normal")
    ax.set_xticks(range(L), cols)
    ax.set_yticks(range(V), [pretty(n) for n in names])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set(xlabel="Layer", ylabel="Sampling step")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cb.set_label(cbar_label, fontsize=8)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)
    if percent:
        pct_axis(cb.ax)
    return fig


def seq_cmap():
    return LinearSegmentedColormap.from_list("aau_seq", ["#F6F5FA", "#9FD0E0", AAU["sapphire"], AAU["blue"]])


def div_cmap():
    return LinearSegmentedColormap.from_list("aau_div", [AAU["watermelon"], "#F3C9D0", "white", "#B5DCE8",
                                                         AAU["sapphire"]])


def pct_axis(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:.0f}" if abs(100 * y - round(100 * y)) < 1e-6
                                               else f"{100 * y:.1f}"))


def floor_to(x, step):
    return np.floor(x / step) * step


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"), help="results/ root (default: results)")
    p.add_argument("--run", default="elf-b-xsum_share-time_multidoc_vocab", help="share-time run folder")
    p.add_argument("--out", type=Path, default=Path("figures/slides_share-time"))
    p.add_argument("--metric", default="vocab_top1", choices=list(METRIC_TEXT))
    p.add_argument("--points", nargs="+", default=["t0", "t0.5", "decoder"], help="points in the line plot")
    p.add_argument("--delta-range", type=float, default=1.0,
                   help="colour scale of the difference heatmaps: +-this many pp (widened if exceeded)")
    p.add_argument("--font-dir", type=Path, default=None, help="folder with Barlow-*.ttf")
    p.add_argument("--paper-l2", action="store_true", help="also show the paper's L2 probes in shared_vs_paper")
    args = p.parse_args(argv)

    family = setup_style(args.font_dir)
    res = load(args.results / args.run / "selection.json")
    if "variants" not in res:
        sys.exit(f"{args.run} is not a shared-probe run (no 'variants')")
    names = variant_names(res["variants"])
    L = res["layers_per_variant"]
    elf0 = not trivial_layer0({"meta": res["meta"], "configs": {}})
    cols = ["in" if (l == 0 and elf0) else str(l) for l in range(L)]
    base = load_baseline(res, args.results)
    missing = [t for t in res["variants"] if t not in base]
    print(f"{res['meta']['tag']} (share={res['share']}, objective={res.get('objective', 'prompt')}): "
          f"{len(names)} points x {L} layers; dedicated runs found for {len(base)}/{len(names)}"
          + (f" (missing: {', '.join(missing)})" if missing else ""))
    tests = [t for t in ("id", "ood") if t in res["test"]["selected"]]
    m = args.metric
    if not has(res, "selected", tests[0], m):
        sys.exit(f"metric {m!r} not in {args.run}; try --metric all")
    mtext = METRIC_TEXT[m]
    rows, notes = [], []

    # 1. Shared-probe rate, point x layer.
    for test in tests:
        rate, lo, hi = _grid(res, "selected", test, m)
        vmin = min(floor_to(np.nanmin(rate), 0.01), 0.99)
        fig = heatmap(rate, names, cols, seq_cmap(), vmin, 1.0, lambda x: f"{100 * x:.1f}", f"{mtext} (%)",
                      percent=True)
        save(fig, args.out, f"shared_accuracy_{test}")
        ded = _base_grid(res, base, test, m)
        for v, n in enumerate(names):
            for l in range(L):
                rows.append(dict(point=n, layer=cols[l], test=test, metric=m, shared=rate[v, l], shared_lo=lo[v, l],
                                 shared_hi=hi[v, l], dedicated=ded[v, l], delta_pp=100 * (rate[v, l] - ded[v, l])))
        notes.append(f"shared_accuracy_{test}: {mtext.lower()} of the shared probe, {test} test; "
                     f"range {100 * np.nanmin(rate):.1f}-{100 * np.nanmax(rate):.1f}%.")

    # 2. Same, unseen token types only.
    uf = unseen_field(m)
    if has(res, "selected", "id", uf):
        rate, lo, hi = _grid(res, "selected", "id", uf)
        vmin = min(floor_to(np.nanmin(rate), 0.01), 0.99)
        fig = heatmap(rate, names, cols, seq_cmap(), vmin, 1.0, lambda x: f"{100 * x:.1f}",
                      f"{mtext}, unseen types (%)", percent=True)
        save(fig, args.out, "shared_unseen_id")
        ded = _base_grid(res, base, "id", uf)
        for v, n in enumerate(names):
            for l in range(L):
                rows.append(dict(point=n, layer=cols[l], test="id_unseen_types", metric=m, shared=rate[v, l],
                                 shared_lo=lo[v, l], shared_hi=hi[v, l], dedicated=ded[v, l],
                                 delta_pp=100 * (rate[v, l] - ded[v, l])))
        notes.append(f"shared_unseen_id: as shared_accuracy_id, only test tokens whose token type never occurred "
                     f"in training (few tokens, wide CIs); range {100 * np.nanmin(rate):.1f}-"
                     f"{100 * np.nanmax(rate):.1f}%.")
    else:
        print(f"note: {uf} not in {args.run}; skipping shared_unseen_id")

    # 3. Shared - dedicated.
    for test in tests:
        rate, lo, hi = _grid(res, "selected", test, m)
        ded = _base_grid(res, base, test, m)
        if np.isnan(ded).all():
            print(f"note: no dedicated {m} rates for {test}; skipping shared_minus_dedicated_{test}")
            continue
        delta = 100 * (rate - ded)
        outside = (ded < lo) | (ded > hi)
        r = max(args.delta_range, float(np.nanmax(np.abs(delta))))
        fig = heatmap(delta, names, cols, div_cmap(), -r, r, lambda x: f"{x:+.2f}".replace("-", "\u2212"),
                      "Shared − dedicated (pp)", bold=outside)
        save(fig, args.out, f"shared_minus_dedicated_{test}")
        a = np.abs(delta)
        notes.append(f"shared_minus_dedicated_{test}: shared minus dedicated {mtext.lower()}, percentage points "
                     f"({test}). |difference| median {np.nanmedian(a):.2f} pp, max {np.nanmax(a):.2f} pp; "
                     f"{int(np.nansum(a <= 0.1))}/{int(np.sum(~np.isnan(a)))} cells within 0.1 pp. Bold: dedicated "
                     f"rate outside the shared probe's 95% CI ({int(outside.sum())} cells; shared better in "
                     f"{int((outside & (delta > 0)).sum())}, worse in {int((outside & (delta < 0)).sum())}).")

    # 4. Lines: shared vs dedicated for a few points.
    pts = [n for n in args.points if n in names]
    if pts:
        rate, lo, hi = _grid(res, "selected", "id", m)
        ded = _base_grid(res, base, "id", m)
        colours = [AAU["blue"], AAU["orange"], AAU["petroleum"], AAU["watermelon"], AAU["sapphire"], AAU["moss"],
                   AAU["hazelnut"]]
        fig, ax = plt.subplots(figsize=(FULL_W, 2.45))
        x = np.arange(L)
        ymin = 1.0
        for i, n in enumerate(pts):
            v, c = names.index(n), colours[i % len(colours)]
            ax.fill_between(x, lo[v], hi[v], color=c, alpha=0.15, linewidth=0)
            ax.plot(x, rate[v], color=c, marker="o", label=pretty(n))
            if not np.isnan(ded[v]).all():
                ax.plot(x, ded[v], color=c, linestyle=(0, (4, 2)), linewidth=1.2)
            ymin = min(ymin, np.nanmin(lo[v]), np.nanmin(ded[v]) if not np.isnan(ded[v]).all() else 1.0)
        ax.set_xticks(x, cols)
        ax.set_ylim(floor_to(ymin - 0.002, 0.005), 1.0005)
        pct_axis(ax)
        ax.set(xlabel="Layer", ylabel=f"{mtext} (%)")
        steps = ax.get_legend_handles_labels()[0]
        styles = [Line2D([], [], color=AAU["gray"], marker="o", label="shared over time"),
                  Line2D([], [], color=AAU["gray"], linestyle=(0, (4, 2)), linewidth=1.2, label="dedicated per step")]
        blank = [Line2D([], [], linestyle="none", label=" ")] * max(0, len(steps) - len(styles))
        ax.legend(handles=steps + styles + blank, loc="lower left", ncol=2)
        save(fig, args.out, "shared_vs_dedicated_lines")
        notes.append("shared_vs_dedicated_lines: in-distribution test, solid = shared probe with 95% bootstrap CI "
                     f"band, dashed = dedicated probes; steps {', '.join(pretty(n) for n in pts)}.")

    # 5. Selected shared probe vs the paper's probes trained the same way.
    keys = [k for k in PAPER if "id" in res["test"].get(k, {}) and (args.paper_l2 or not k.endswith("_l2"))]
    if keys:
        f = m if all(has(res, k, "id", m) for k in keys) else "all"
        fig, ax = plt.subplots(figsize=(FULL_W, 2.45))
        x = np.arange(L)
        series = [("selected", "selected probe (shared over time)", AAU["blue"], "-")] + \
                 [(k, *PAPER[k]) for k in keys]
        for k, lab, c, ls in series:
            r = _grid(res, k, "id", f)[0]
            ax.fill_between(x, r.min(0), r.max(0), color=c, alpha=0.12, linewidth=0)
            ax.plot(x, r.mean(0), color=c, linestyle=ls, marker="o" if k == "selected" else None,
                    linewidth=2.2 if k == "selected" else 1.4, label=lab)
        ax.set_xticks(x, cols)
        ax.set_ylim(floor_to(ax.get_ylim()[0], 0.01), 1.002)
        pct_axis(ax)
        ax.set(xlabel="Layer", ylabel=f"{METRIC_TEXT[f]} (%)")
        ax.legend(loc="lower left", ncol=2)
        save(fig, args.out, "shared_vs_paper")
        notes.append(f"shared_vs_paper: {METRIC_TEXT[f].lower()}, in-distribution test; line = mean over the "
                     f"{len(names)} steps, band = min..max over steps. Every probe is shared over time.")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "numbers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    chosen = sorted({res["pool"][c]["arch"] for c in res["chosen"]})
    header = [f"Run: {args.run}; metric: {mtext.lower()}; font: {family}.",
              f"Selected architecture of the {len(res['chosen'])} shared probes: {', '.join(chosen)}.",
              "Sampling step = point of the ELF trajectory whose prompt-row states are probed "
              "(t = 0 first step ... t = 0.9, then the decoder step). Rates are % of test tokens.", ""]
    (args.out / "README.txt").write_text("\n".join(header + notes) + "\n")
    print("\n".join(header + notes))
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
