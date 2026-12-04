from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd



WIN_ROOT = Path("/home/hail/HDD/inter_win")
LOSE_ROOT = Path("/home/hail/HDD/inter_lose")

PT_STEMS = {
    "48x5": "20260722_lr1e-4.pb.gz",
    "128x10": "20260801_lr1e-4.pb.gz",
    "192x16": "20260801_lr1e-4.pb.gz",
    "256x20": "20260801_lr1e-4.pb.gz",
}

OUT_DIR = Path("/home/hail/chess_pt/figure")

LC0_COLOR = "#4C72B0"  # blue
PT_COLOR = "#DD8452"   # orange


def full_pt_stem(network: str) -> str:
    return f"{network}_{PT_STEMS[network]}"


def read_one_game(path: Path, move_outcome: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=["move_ply", "white_active", "prob(lc0)", "prob(PT)"],
    )
    df = df[df["white_active"] == "white"]
    if df.empty:
        return pd.DataFrame()

    df["move_ply"] = pd.to_numeric(df["move_ply"], errors="coerce")
    df["prob(lc0)"] = pd.to_numeric(df["prob(lc0)"], errors="coerce")
    df["prob(PT)"] = pd.to_numeric(df["prob(PT)"], errors="coerce")
    df = df.dropna(subset=["move_ply", "prob(lc0)", "prob(PT)"])
    if df.empty:
        return df

    df["move_ply"] = df["move_ply"].astype(int)
    for column in ("prob(lc0)", "prob(PT)"):
        if not df[column].between(0.0, 1.0).all():
            raise ValueError(f"{column} outside [0, 1] in {path}")

    df["move_number"] = df["move_ply"] // 2
    df["game_id"] = path.stem
    df["move_outcome"] = move_outcome

    long = pd.melt(
        df,
        id_vars=["game_id", "move_number", "move_outcome"],
        value_vars=["prob(lc0)", "prob(PT)"],
        var_name="policy",
        value_name="prob",
    )
    long["policy"] = long["policy"].map({"prob(lc0)": "LC0", "prob(PT)": "PT"})
    return long


def build_data(network: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for root, move_outcome in ((WIN_ROOT, "win"), (LOSE_ROOT, "lose")):
        net_dir = root / full_pt_stem(network)
        for path in sorted(net_dir.glob("*.csv")):
            frame = read_one_game(path, move_outcome)
            if not frame.empty:
                frames.append(frame)

    if not frames:
        raise RuntimeError(f"No usable rows for network: {network}")

    data = pd.concat(frames, ignore_index=True)
    print(
        f"[data:{network}] games={data['game_id'].nunique():,} "
        f"rows={len(data):,} max_move_number={data['move_number'].max()}"
    )
    return data


def aggregate_overall(data: pd.DataFrame) -> pd.DataFrame:
    """Mean LC0/PT likelihood by move_number and policy and outcome."""
    result = (
        data.groupby(["policy", "move_outcome", "move_number"], as_index=False)
        .agg(
            likelihood_mean=("prob", "mean"),
            likelihood_std=("prob", "std"),
            n_observations=("prob", "size"),
            n_games=("game_id", "nunique"),
        )
    )
    result["likelihood_se"] = result["likelihood_std"] / np.sqrt(result["n_observations"])
    result["likelihood_ci95"] = 1.96 * result["likelihood_se"]
    return result.sort_values(["policy", "move_outcome", "move_number"]).reset_index(drop=True)


def winner_table_overall(agg_overall: pd.DataFrame) -> pd.DataFrame:
    """Pivot to one row per (move_outcome, move_number) with both models'
    means, plus which model is higher, by how much, and that model's own
    95% CI (carried along so the winner-marker plot can shade it)."""
    mean_wide = agg_overall.pivot_table(
        index=["move_outcome", "move_number"], columns="policy", values="likelihood_mean",
    ).reset_index().dropna(subset=["LC0", "PT"])
    ci_wide = agg_overall.pivot_table(
        index=["move_outcome", "move_number"], columns="policy", values="likelihood_ci95",
    ).reset_index()

    wide = mean_wide.merge(
        ci_wide, on=["move_outcome", "move_number"], suffixes=("_mean", "_ci95"),
    )
    pt_higher = wide["PT_mean"] >= wide["LC0_mean"]
    wide["higher_model"] = np.where(pt_higher, "PT", "LC0")
    wide["higher_likelihood"] = np.where(pt_higher, wide["PT_mean"], wide["LC0_mean"])
    wide["higher_ci95"] = np.where(pt_higher, wide["PT_ci95"], wide["LC0_ci95"])
    wide = wide.rename(columns={"LC0_mean": "likelihood_mean_LC0", "PT_mean": "likelihood_mean_PT"})
    return wide.sort_values(["move_outcome", "move_number"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plotting: 1x2 grid, Win panel and Lose panel side by side. Same winner-
# marker language as plot_policy.py's plot_winner_marker_overall -- only the
# higher of LC0's and PT's mean is drawn, as one line, with the marker at
# each point colored by which model produced that value -- plus a shaded
# 95% CI band (of whichever model is higher) around that line. No
# truncation by game length -- every move number present in the full
# win/lose data is plotted, however few games reach that far.
# ---------------------------------------------------------------------------

def _plot_winner_panel(ax: plt.Axes, sub: pd.DataFrame) -> None:
    sub = sub.sort_values("move_number")
    pt_higher = sub["higher_model"] == "PT"

    ax.fill_between(
        sub["move_number"],
        sub["higher_likelihood"] - sub["higher_ci95"],
        sub["higher_likelihood"] + sub["higher_ci95"],
        color="0.6", alpha=0.15, zorder=0, linewidth=0,
    )
    ax.plot(
        sub["move_number"], sub["higher_likelihood"],
        color="0.6", linestyle="-", linewidth=1.2, zorder=1,
    )
    ax.scatter(
        sub.loc[pt_higher, "move_number"], sub.loc[pt_higher, "higher_likelihood"],
        facecolors="black", edgecolors="black", s=26, zorder=2,
    )
    ax.scatter(
        sub.loc[~pt_higher, "move_number"], sub.loc[~pt_higher, "higher_likelihood"],
        facecolors="white", edgecolors="black", s=26, zorder=2, linewidths=1.2,
    )

    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_win_lose_grid(wt_overall: pd.DataFrame, output_path: Path, network: str) -> None:
    win = wt_overall[wt_overall["move_outcome"] == "win"]
    lose = wt_overall[wt_overall["move_outcome"] == "lose"]
    if win.empty or lose.empty:
        raise RuntimeError("Both win-side and lose-side observations are required.")

    max_move = int(wt_overall["move_number"].max())

    fig, (ax_win, ax_lose) = plt.subplots(
        1, 2, figsize=(18, 6), sharey=True, constrained_layout=True,
    )

    _plot_winner_panel(ax_win, win)
    _plot_winner_panel(ax_lose, lose)

    ax_win.set_title("Win", fontsize=12, fontweight="bold")
    ax_lose.set_title("Lose", fontsize=12, fontweight="bold")
    ax_win.set_ylabel("Likelihood")
    for ax in (ax_win, ax_lose):
        ax.set_xlabel("Move number")
        ax.set_xlim(0, max_move + 1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))

    marker_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=7,
               markerfacecolor="black", markeredgecolor="black", label="PT higher"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=7,
               markerfacecolor="white", markeredgecolor="black", label="LC0 higher"),
    ]
    ax_win.legend(handles=marker_handles, loc="upper left", fontsize=9)

    fig.suptitle(
        f"Network: {network}  (● black = PT higher, ○ white = LC0 higher) "
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved -> {output_path}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_for_network(network: str) -> None:
    data = build_data(network)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    agg_overall = aggregate_overall(data)
    wt_overall = winner_table_overall(agg_overall)
    wt_overall.insert(0, "network", network)
    overall_csv = OUT_DIR / f"likelihood_agent_white_inter_{network}_overall.csv"
    overall_png = OUT_DIR / f"likelihood_agent_white_inter_{network}_overall.png"
    wt_overall.to_csv(overall_csv, index=False)
    print(f"[table] saved -> {overall_csv} ({len(wt_overall):,} rows)")
    plot_win_lose_grid(wt_overall, overall_png, network)


def main() -> None:
    for network in PT_STEMS:
        print(f"\n=== {network} ({PT_STEMS[network]}) ===")
        run_for_network(network)


if __name__ == "__main__":
    main()
