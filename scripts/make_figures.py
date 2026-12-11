"""Redraw the presentation figures from the small result files in results/.

Inputs
    --figdata   results/figdata  (made on the cluster by scripts/figure_data.py; unpacked figdata.tar.gz)
    --extremes  results/extremes.npz  (scripts/export_extremes.py)
Output (in --out): base_lattices.png, q1_bound.png, q1_3d_check.png, q3_curves.png, q3_targets.png, q3_voxel.png,
cross_best_vs_worst.png. Each figure is sized for a 16:9 slide (about 12-13 in wide, text 18-24 pt).

Example: python scripts/make_figures.py --figdata results/figdata --extremes results/extremes.npz --out figures
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from trussthermo.geometry import NODES_INIT, zheng_to_periodic  # noqa: E402
from viewer_data import draw_segments, segments  # noqa: E402

RHO = 0.15
BLUE, ORANGE, GREEN, PURPLE, RED, GREY = "#1f4e9c", "#e07b00", "#2a9d3f", "#8e44ad", "#d62728", "#7f7f7f"
METHODS = [("cmaes", "CMA-ES", BLUE, "-"), ("ppo_exact", "PPO", ORANGE, "-"),
           ("policy_exact", "reward-weighted policy", GREEN, "-"), ("gradient", "surrogate gradient", PURPLE, "-"),
           ("ppo_surrogate", "PPO, surrogate reward", ORANGE, "--"),
           ("policy_surrogate", "policy, surrogate reward", GREEN, "--"), ("random", "random sampling", "0.45", "-")]


def style():
    plt.rcParams.update({"font.size": 24, "axes.titlesize": 24, "axes.labelsize": 24, "xtick.labelsize": 18,
                         "ytick.labelsize": 18, "legend.fontsize": 20, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", os.path.join(out, name))


def directional(C, k):
    """Directional Young's moduli (from the compliance diagonal) and conductivities, per structure (n, 3)."""
    return 1 / np.einsum("nii->ni", np.linalg.inv(C))[:, :3], np.einsum("nii->ni", k)


def ratios(d):
    """Trace and largest directional stiffness/conductivity ratios for strut and voxel models of one voxel file."""
    trb = d["C_beam"][:, :3, :3].sum((1, 2)) / np.trace(d["k_net"], axis1=1, axis2=2)
    trv = d["C_vox"][:, :3, :3].sum((1, 2)) / np.trace(d["k_vox"], axis1=1, axis2=2)
    Eb, kb = directional(d["C_beam"], d["k_net"])
    Ev, kv = directional(d["C_vox"], d["k_vox"])
    return trb, trv, (Eb / kb).max(1), (Ev / kv).max(1)


def fig_base_lattices(out):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trussthermo", "base_lattices")
    fig = plt.figure(figsize=(12, 4.4))
    for j, (n, lab) in enumerate((("sc", "simple cubic"), ("bcc", "body-centred cubic"), ("fcc", "octet (FCC)"))):
        A = np.loadtxt(os.path.join(here, n, "A_S.csv"), delimiter=",")
        S = np.array(draw_segments(zheng_to_periodic(A, NODES_INIT))[0])
        ax = fig.add_axes([j / 3, 0.0, 1 / 3, 0.85], projection="3d")
        for x0, y0, z0, x1, y1, z1 in S:
            ax.plot([x0, x1], [y0, y1], [z0, z1], color=BLUE, lw=3.5, solid_capstyle="round")
        ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.view_init(elev=18, azim=-60)
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_zlim(-1.05, 1.05)
        fig.text(j / 3 + 1 / 6, 0.9, lab, ha="center", fontsize=24)
    save(fig, out, "base_lattices.png")


def fig_q1_bound(fd, out):
    q1 = np.load(os.path.join(fd, "q1_sample.npz"))
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for ax, tag, title in zip(axs, ("ours_0.15", "eth_0.15"), ("Our generated set", "ETH set (Zheng et al.)")):
        E, k = q1[tag + "_E"].ravel(), q1[tag + "_k"].ravel()
        above = int((E > k * (1 + 1e-6)).sum())
        ax.hexbin(k, E, xscale="log", yscale="log", gridsize=45, bins="log", cmap="viridis", mincnt=1,
                  extent=(np.log10(3e-3), np.log10(0.2), np.log10(2e-4), np.log10(0.2)))
        ax.plot([2e-4, 0.2], [2e-4, 0.2], color=RED, lw=2.5)
        ax.text(3.5e-3, 0.06, "E = κ\n(the bound)", color=RED, fontsize=20, va="center")
        ax.text(0.17, 2.6e-4, f"{above} of {len(E) // 1000}k\nabove the line", ha="right", va="bottom", fontsize=20)
        ax.set_title(title); ax.set_xlabel("conductivity κ / k$_s$")
        ax.set_xlim(3e-3, 0.2); ax.set_ylim(2e-4, 0.2)
        print(f"  Q1 {tag}: {above} of {len(E)} directions above E = kappa")
    axs[0].set_ylabel("Young's modulus E / E$_s$")
    fig.tight_layout()
    save(fig, out, "q1_bound.png")


def fig_q1_3d(fd, out):
    R = [ratios(np.load(os.path.join(fd, "voxel", f))) for f in ("voxel_gen1000.npz", "voxel_eth1000.npz")]
    trb, trv, db, dv = [np.concatenate([r[i] for r in R]) for i in range(4)]
    print(f"  Q1 3D model: trace ratio > 1 in {(trv > 1).sum()} of {len(trv)} (max {trv.max():.3f}); "
          f"directional max {dv.max():.3f}")
    bins = np.linspace(0.0, 1.2, 49)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for ax, (s, v, title, xl) in zip(axs, [(trb, trv, "Summed x+y+z: 4% above 1", "C$_{iijj}$/E$_s$  ÷  tr κ/k$_s$"),
                                           (db, dv, "Per direction: all below 1",
                                            "max$_a$ (E$_a$/E$_s$) ÷ (κ$_{aa}$/k$_s$)")]):
        ax.hist(s, bins=bins, color="0.65", label="strut model")
        ax.hist(v, bins=bins, histtype="step", lw=3, color="#1f77b4", label="3D model (voxel)")
        ax.axvline(1, color=RED, lw=2.5)
        ax.set_title(title); ax.set_xlabel(xl); ax.set_xlim(0, 1.22); ax.set_xticks([0.25, 0.5, 0.75, 1.0])
    axs[0].set_ylabel("structures"); axs[0].set_ylim(0, 185); axs[0].set_yticks([50, 100, 150])
    axs[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, out, "q1_3d_check.png")


def load_summaries(fd):
    summ = {}
    sdir = os.path.join(fd, "summary")
    for fn in sorted(os.listdir(sdir)):
        with open(os.path.join(sdir, fn)) as f:
            for obj, v in json.load(f).items():
                summ.setdefault(obj, {}).update(v)
    return summ


def fig_q3_curves(summ, out):
    fig, axs = plt.subplots(1, 2, figsize=(9.3, 5.6))
    for ax, obj in zip(axs, ("shear_efficiency", "cross_decoupled")):
        for key, lab, col, ls in METHODS:
            rs = summ[obj][key]
            x = np.array(rs[0]["curve"])[:, 0]
            Y = np.array([np.interp(x, np.array(r["curve"])[:, 0], np.array(r["curve"])[:, 1]) for r in rs])
            mu, sd = Y.mean(0), Y.std(0, ddof=1)
            ax.plot(x, np.exp(mu), color=col, ls=ls, lw=3, label=lab)
            ax.fill_between(x, np.exp(mu - sd), np.exp(mu + sd), color=col, alpha=0.12, lw=0)
            b = np.array([r["best"] for r in rs])
            print(f"  Q3 {obj:16s} {key:17s} best exp(mean log) {np.exp(b.mean()):7.3f}")
        ax.axhline(np.exp(summ[obj]["dataset"]["dataset_max"]), color="k", ls=":", lw=2.5)
        ax.set_xscale("log"); ax.set_xlim(20, 10000); ax.set_xticks([100, 1000, 10000])
        ax.set_xticklabels(["100", "1k", "10k"]); ax.set_xlabel("exact evaluations")
    axs[0].set_ylim(0.22, 1.04); axs[0].set_ylabel("best value found"); axs[0].set_title("Shear eff. (1 = bound)")
    axs[1].set_yscale("log"); axs[1].set_ylim(1, 80); axs[1].set_yticks([1, 3, 10, 30])
    axs[1].set_yticklabels(["1×", "3×", "10×", "30×"]); axs[1].minorticks_off(); axs[1].set_title("Cross decoupling")
    h, lab = axs[0].get_legend_handles_labels()
    h.append(Line2D([], [], color="k", ls=":", lw=2.5)); lab.append("best in ETH set (965k)")
    fig.legend(h, lab, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.6)
    fig.tight_layout()
    save(fig, out, "q3_curves.png")


def fig_q3_targets(fd, summ, out):
    t = np.load(os.path.join(fd, "q3_targets.npz"), allow_pickle=True)
    q1 = np.load(os.path.join(fd, "q1_sample.npz"))
    tg = [("target_inside", "inside data"), ("target_edge", "edge of data"), ("target_beyond_data", "beyond data"),
          ("target_beyond_bound", "beyond bound")]
    meth = [("cmaes", "CMA-ES"), ("ppo_exact", "PPO"), ("policy_exact", "RW policy"), ("gradient", "gradient"),
            ("ppo_surrogate", "PPO-sur"), ("policy_surrogate", "RW-sur"), ("random", "random")]
    H = np.array([[sum(int(r["best"] > -2 * 0.05 ** 2 and r["hit"]) for r in summ[o][m]) for m, _ in meth] for o, _ in tg])
    print("  Q3 target hits (rows: inside, edge, beyond data, beyond bound; columns:", [m for m, _ in meth], ")\n", H)
    # target positions: first two at the mean of the CMA-ES designs that hit them; the others by their definitions
    hit = {o: [x for x in summ[o]["cmaes"] if x["hit"]] for o in ("target_inside", "target_edge")}
    k_in, r_in = (np.mean([x[f] for x in hit["target_inside"]]) for f in ("best_k_rel", "best_ratio"))
    k_ed, r_ed = (np.mean([x[f] for x in hit["target_edge"]]) for f in ("best_k_rel", "best_ratio"))
    targ = {"target_inside": (k_in, r_in), "target_edge": (k_ed, r_ed),
            "target_beyond_data": (min(0.9, 1.5 * k_ed), 0.95), "target_beyond_bound": (k_in, 1.3)}
    cols = {"target_inside": GREEN, "target_edge": BLUE, "target_beyond_data": ORANGE, "target_beyond_bound": PURPLE}
    E, k = q1["eth_0.15_E"][:, 2], q1["eth_0.15_k"][:, 2]
    fig = plt.figure(figsize=(13, 5.8))
    ax = fig.add_axes([0.08, 0.17, 0.40, 0.72])
    ax.hexbin(k / RHO, E / k, gridsize=40, bins="log", cmap="Greys", mincnt=1, extent=(0, 0.95, 0, 1.4), alpha=0.8)
    ax.axhline(1, color=RED, lw=2.5)
    ax.text(0.03, 1.02, "bound E/κ = 1", color=RED, fontsize=18, va="bottom")
    for o, _ in tg:
        b = t[f"{o}|cmaes|best"]
        ax.scatter(b[:, 1] / RHO, b[:, 0] / b[:, 1], s=60, color=cols[o], edgecolor="white", lw=0.8, zorder=3)
        ax.scatter(*targ[o], marker="*", s=600, facecolor="none", edgecolor=cols[o], lw=2.5, zorder=4)
    ax.set_xlim(0, 0.95); ax.set_ylim(0, 1.42); ax.set_xticks([0.2, 0.4, 0.6, 0.8]); ax.set_yticks([0.5, 1.0])
    ax.set_xlabel("κ$_{zz}$ / (ρ k$_s$)"); ax.set_ylabel("E$_z$/E$_s$  ÷  κ$_{zz}$/k$_s$")
    ax.set_title("Targets (☆) and CMA-ES best (●)")
    ax2 = fig.add_axes([0.62, 0.17, 0.37, 0.72])
    ax2.imshow(H, cmap="Blues", vmin=0, vmax=10, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax2.text(j, i, str(H[i, j]), ha="center", va="center", fontsize=20, color="white" if H[i, j] > 6 else "black")
    ax2.set_yticks(range(4)); ax2.set_yticklabels([lab for _, lab in tg])
    for tl, (o, _) in zip(ax2.get_yticklabels(), tg):
        tl.set_color(cols[o])
    ax2.set_xticks(range(len(meth))); ax2.set_xticklabels([lab for _, lab in meth], rotation=40, ha="right")
    ax2.set_title("Seeds hitting target (of 10)")
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.tick_params(length=0)
    save(fig, out, "q3_targets.png")


def fig_q3_voxel(fd, out):
    dvz = np.load(os.path.join(fd, "voxel", "voxel_designs.npz"), allow_pickle=True)
    dve = np.load(os.path.join(fd, "voxel", "voxel_eth_best.npz"), allow_pickle=True)
    grp = lambda d, g: np.array([s.startswith(g) for s in d["name"]])  # noqa: E731
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, obj, key in ((axs[0], "shear_efficiency", "shear"), (axs[1], "cross_decoupled", "cross")):
        groups = [("ETH best 20", dve, grp(dve, obj), GREY), ("ours (steered) 20", dvz, grp(dvz, obj), BLUE)]
        if key == "shear":
            groups = [("BCC", dvz, np.array([s == "std:BCC" for s in dvz["name"]]), GREEN)] + groups
        for i, (lab, d, m, col) in enumerate(groups):
            s, v = d[f"strut_{key}"][m], d[f"vox_{key}"][m]
            jx = rng.uniform(-0.07, 0.07, m.sum())
            for a, b, j in zip(s, v, jx):
                ax.plot([i - 0.18 + j, i + 0.18 + j], [a, b], color=col, lw=0.8, alpha=0.4)
            ax.scatter(i - 0.18 + jx, s, s=70, facecolor="white", edgecolor=col, lw=2, zorder=3)
            ax.scatter(i + 0.18 + jx, v, s=70, color=col, zorder=3)
            ax.plot([i + 0.05, i + 0.31], [np.median(v)] * 2, color="k", lw=3, zorder=4)
            print(f"  Q3 3D model {key} {lab:18s} strut median {np.median(s):.3f}  3D-model median {np.median(v):.3f}")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0].replace(" 20", "\n(top 20)").replace(" (steered)", "") for g in groups])
        ax.set_xlim(-0.6, len(groups) - 0.4)
    axs[0].set_ylim(0.55, 1.04); axs[0].set_ylabel("shear eff. (1 = bound)"); axs[0].set_title("Shear: ours stays ahead in 3D")
    axs[1].set_yscale("log"); axs[1].set_ylim(0.8, 90); axs[1].set_yticks([1, 3, 10, 30])
    axs[1].set_yticklabels(["1×", "3×", "10×", "30×"]); axs[1].minorticks_off()
    axs[1].set_ylabel("decoupling"); axs[1].set_title("Cross: drops in 3D, still ahead")
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", mew=2, ms=10),
         Line2D([], [], marker="o", ls="", color="0.3", ms=10), Line2D([], [], color="k", lw=3)]
    fig.legend(h, ["strut model", "3D model (voxel)", "3D-model median"], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    fig.tight_layout()
    save(fig, out, "q3_voxel.png")


def fig_best_worst(extremes, out):
    X = np.load(extremes, allow_pickle=True)
    fig = plt.figure(figsize=(12, 6.0))
    for j, (w, title, col) in enumerate([("top", "Best: {:.0f}× decoupling", BLUE),
                                         ("bottom", "Worst: {:.3f}× (reversed)", "#b5651d")]):
        p = "cross_decoupled|" + w + "|"
        seg, r, ne, _ = segments(X[p + "adj"][0], X[p + "pos"][0])
        S = np.array(seg)
        ax = fig.add_axes([0.02 + 0.5 * j, 0.2, 0.46, 0.72], projection="3d")
        for x0, y0, z0, x1, y1, z1 in S:
            ax.plot([x0, x1], [y0, y1], [z0, z1], color=col, lw=3.5, solid_capstyle="round")
        c = np.array([-1, 1])
        for a in c:
            for b in c:
                for line in ([c, [a, a], [b, b]], [[a, a], c, [b, b]], [[a, a], [b, b], c]):
                    ax.plot(*line, color="0.8", lw=1)
        o = np.array([-1.25, -1.25, -1.25])
        for v, lab in ((np.array([1.5, 0, 0]), "x"), (np.array([0, 1.5, 0]), "y"), (np.array([0, 0, 1.5]), "z")):
            ax.quiver(*o, *v * 0.6, color="k", lw=2, arrow_length_ratio=0.25)
            ax.text(*(o + v * 0.75), lab, fontsize=20)
        ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.view_init(elev=18, azim=-60)
        ax.set_xlim(-1.3, 1.1); ax.set_ylim(-1.3, 1.1); ax.set_zlim(-1.3, 1.1)
        rr = X[p + "E"][0] / X[p + "kappa"][0]
        fig.text(0.25 + 0.5 * j, 0.93, title.format(np.exp(X[p + "reward"][0])), ha="center", fontsize=24, color=col)
        fig.text(0.25 + 0.5 * j, 0.15, "E/κ (1 = bound):  x %s   y %s   z %s"
                 % tuple(f"{v:.2g}" if v < 0.995 else "1.0" for v in rr), ha="center", fontsize=20)
        fig.text(0.25 + 0.5 * j, 0.06, f"{ne} struts, radius {r:.3f} (cell = 2)", ha="center", fontsize=18, color="0.35")
        print(f"  {w}: E/kappa per axis {np.round(rr, 4)}, kappa {np.round(X[p + 'kappa'][0], 4)}")
    save(fig, out, "cross_best_vs_worst.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figdata", default="results/figdata")
    ap.add_argument("--extremes", default="results/extremes.npz")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    summ = load_summaries(a.figdata)
    fig_base_lattices(a.out)
    fig_q1_bound(a.figdata, a.out)
    fig_q1_3d(a.figdata, a.out)
    fig_q3_curves(summ, a.out)
    fig_q3_targets(a.figdata, summ, a.out)
    fig_q3_voxel(a.figdata, a.out)
    fig_best_worst(a.extremes, a.out)


if __name__ == "__main__":
    main()
