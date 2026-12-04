from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BEGIN_TOP = Path("/home/hail/HDD/inter_mid")
POLICY_TABLE_ROOT = Path("/home/hail/HDD/inter_policy_table")

PT_STEMS = {
    "48x5": "20260722_lr1e-4.pb.gz",
    "128x10": "20260801_lr1e-4.pb.gz",
    "192x16": "20260801_lr1e-4.pb.gz",
    "256x20": "20260801_lr1e-4.pb.gz",
}

N_GAMES = 3000
SEED = 42
# No max move-number cutoff: every move number present in the sampled games
# is included, however few games back it at the tail.

OUT_DIR = Path("/home/hail/chess_pt/figure")

RESULT_COLUMN: str | None = None
RESULT_COLUMN_CANDIDATES = ("result", "game_result", "outcome", "winner")

GAME_RESULTS_CSV: Path | None = None
GAME_RESULTS_GAME_ID_COLUMN = "game_id"
GAME_RESULTS_RESULT_COLUMN = "result"

EXCLUDE_DRAWS = True

LC0_COLOR = "#4C72B0"  # blue
PT_COLOR = "#DD8452"   # orange

# (label, min num_ply, max num_ply inclusive; None = no upper bound, linestyle).
# A game is assigned to exactly one length group by its own ``num_ply``
# (total game length), not by truncating move number.
LENGTH_GROUPS = [
    ("short (num_ply 1-30)", 1, 30, "-"),
    ("medium (num_ply 31-60)", 31, 60, "--"),
    ("long (num_ply 61+)", 61, None, ":"),
]

# Distinct colors per length group for plot_winner_marker, where line color
# is the only thing distinguishing the three groups (linestyle alone was too
# hard to tell apart once markers are drawn on top).
LENGTH_GROUP_COLORS = {
    "short (num_ply 1-30)": "#55A868",   # green
    "medium (num_ply 31-60)": "#8172B2",  # purple
    "long (num_ply 61+)": "#937860",      # brown
}


# ---------------------------------------------------------------------------
# File and result helpers
# ---------------------------------------------------------------------------

def full_pt_stem(network: str) -> str:
    return f"{network}_{PT_STEMS[network]}"


def csv_filenames(directory: Path) -> set[str]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    return {path.name for path in directory.iterdir() if path.suffix.lower() == ".csv"}


def sample_common_files() -> list[str]:
    """Use exactly the same sampled filenames for all four networks."""
    common = csv_filenames(BEGIN_TOP)
    for network in PT_STEMS:
        common &= csv_filenames(POLICY_TABLE_ROOT / full_pt_stem(network))

    common_files = sorted(common)
    if not common_files:
        raise RuntimeError("No game CSV is shared by the top data and all networks.")

    sample_size = min(N_GAMES, len(common_files))
    files = random.Random(SEED).sample(common_files, sample_size)
    print(
        f"[sample] common_games={len(common_files):,} "
        f"sampled_games={len(files):,} seed={SEED}"
    )
    return files


def load_external_results() -> dict[str, object] | None:
    if GAME_RESULTS_CSV is None:
        return None

    results = pd.read_csv(
        GAME_RESULTS_CSV,
        usecols=[GAME_RESULTS_GAME_ID_COLUMN, GAME_RESULTS_RESULT_COLUMN],
    )
    if results[GAME_RESULTS_GAME_ID_COLUMN].duplicated().any():
        raise ValueError(f"Duplicate game_id rows in {GAME_RESULTS_CSV}")
    return dict(
        zip(
            results[GAME_RESULTS_GAME_ID_COLUMN].astype(str),
            results[GAME_RESULTS_RESULT_COLUMN],
        )
    )


def normalize_final_result(value: object) -> str:
    """Convert one final-result value to white, black, or draw."""
    if pd.isna(value):
        raise ValueError("Final game result is missing.")

    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if np.isclose(numeric, 1.0):
            return "white"
        if np.isclose(numeric, 0.0):
            return "black"
        if np.isclose(numeric, 0.5):
            return "draw"

    text = str(value).strip().lower().replace(" ", "_")
    white_values = {
        "1-0", "1", "1.0", "white", "w", "white_win", "white_won", "백", "백승",
    }
    black_values = {
        "0-1", "0", "0.0", "black", "b", "black_win", "black_won", "흑", "흑승",
    }
    draw_values = {
        "1/2-1/2", "0.5-0.5", "0.5", "draw", "d", "tie", "무승부",
    }

    if text in white_values:
        return "white"
    if text in black_values:
        return "black"
    if text in draw_values:
        return "draw"
    raise ValueError(f"Unsupported final-result value: {value!r}")


def result_column(top: pd.DataFrame) -> str:
    if RESULT_COLUMN is not None:
        if RESULT_COLUMN not in top.columns:
            raise KeyError(
                f"RESULT_COLUMN={RESULT_COLUMN!r} is not present. "
                f"Available columns: {list(top.columns)}"
            )
        return RESULT_COLUMN

    for candidate in RESULT_COLUMN_CANDIDATES:
        if candidate in top.columns:
            return candidate
    raise KeyError(
        "No final-result column found in the top CSV. Set RESULT_COLUMN or "
        "GAME_RESULTS_CSV. "
        f"Available columns: {list(top.columns)}"
    )


def final_result_for_game(
    top: pd.DataFrame,
    external_results: dict[str, object] | None,
) -> str:
    game_ids = top["game_id"].dropna().astype(str).unique()
    if len(game_ids) != 1:
        raise ValueError(f"Expected one game_id per file, found: {game_ids}")
    game_id = game_ids[0]

    if external_results is not None:
        if game_id not in external_results:
            raise KeyError(f"No final result for game_id={game_id!r}")
        raw_result = external_results[game_id]
    else:
        column = result_column(top)
        values = top[column].dropna().unique()
        if len(values) != 1:
            raise ValueError(
                f"Expected one final result in column {column!r} for "
                f"game_id={game_id!r}, found: {values}"
            )
        raw_result = values[0]

    return normalize_final_result(raw_result)


def length_group_for(num_ply: int) -> str:
    for label, lo, hi, _linestyle in LENGTH_GROUPS:
        if num_ply >= lo and (hi is None or num_ply <= hi):
            return label
    raise ValueError(f"num_ply={num_ply} does not fall in any LENGTH_GROUPS band")


# ---------------------------------------------------------------------------
# Data construction and aggregation
# ---------------------------------------------------------------------------

def read_one_game(
    filename: str,
    network: str,
    external_results: dict[str, object] | None,
) -> pd.DataFrame:
    top_path = BEGIN_TOP / filename
    policy_path = POLICY_TABLE_ROOT / full_pt_stem(network) / filename

    # Read the whole top table because the result column name is configurable.
    top = pd.read_csv(top_path)
    required_top = {"game_id", "move_ply", "num_ply"}
    missing_top = required_top - set(top.columns)
    if missing_top:
        raise KeyError(f"Missing columns {sorted(missing_top)} in {top_path}")

    final_result = final_result_for_game(top, external_results)
    if final_result == "draw" and EXCLUDE_DRAWS:
        return pd.DataFrame()

    num_ply_values = top["num_ply"].dropna().unique()
    if len(num_ply_values) != 1:
        raise ValueError(f"Expected one num_ply value for {top_path}, found: {num_ply_values}")
    num_ply = int(num_ply_values[0])

    policy = pd.read_csv(
        policy_path,
        usecols=["game_id", "move_ply", "prob(lc0)", "prob(PT)"],
    )

    top = top[["game_id", "move_ply"]].copy()
    top["move_ply"] = pd.to_numeric(top["move_ply"], errors="coerce")
    policy["move_ply"] = pd.to_numeric(policy["move_ply"], errors="coerce")
    policy["prob(lc0)"] = pd.to_numeric(policy["prob(lc0)"], errors="coerce")
    policy["prob(PT)"] = pd.to_numeric(policy["prob(PT)"], errors="coerce")

    top = top.dropna(subset=["game_id", "move_ply"])
    policy = policy.dropna(subset=["game_id", "move_ply", "prob(lc0)", "prob(PT)"])
    top["move_ply"] = top["move_ply"].astype(int)
    policy["move_ply"] = policy["move_ply"].astype(int)
    # No move-number cutoff: every ply present in the source files is kept.

    if top.duplicated(["game_id", "move_ply"]).any():
        raise ValueError(f"Duplicate top rows in {top_path}")
    if policy.duplicated(["game_id", "move_ply"]).any():
        raise ValueError(f"Duplicate policy rows in {policy_path}")

    merged = top.merge(
        policy,
        on=["game_id", "move_ply"],
        how="inner",
        validate="one_to_one",
    )
    if merged.empty:
        return merged
    for column in ("prob(lc0)", "prob(PT)"):
        if not merged[column].between(0.0, 1.0).all():
            raise ValueError(f"{column} outside [0, 1] in {policy_path}")

    merged["move_number"] = merged["move_ply"] + 1
    merged["move_side"] = np.where(
        merged["move_ply"] % 2 == 0,
        "white",
        "black",
    )
    merged["move_outcome"] = np.where(
        merged["move_side"] == final_result,
        "win",
        "lose",
    )
    merged["length_group"] = length_group_for(num_ply)

    long = pd.melt(
        merged,
        id_vars=["game_id", "move_number", "move_outcome", "length_group"],
        value_vars=["prob(lc0)", "prob(PT)"],
        var_name="policy",
        value_name="prob",
    )
    long["policy"] = long["policy"].map({"prob(lc0)": "LC0", "prob(PT)": "PT"})
    return long


def build_data(
    files: list[str],
    network: str,
    external_results: dict[str, object] | None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for filename in files:
        frame = read_one_game(filename, network, external_results)
        if not frame.empty:
            frames.append(frame)

    if not frames:
        raise RuntimeError(f"No usable decisive-game rows for network: {network}")

    data = pd.concat(frames, ignore_index=True)
    print(
        f"[data:{network}] games={data['game_id'].nunique():,} "
        f"rows={len(data):,} max_move_number={data['move_number'].max()}"
    )
    return data


def aggregate(data: pd.DataFrame) -> pd.DataFrame:
    """Mean LC0/PT likelihood by move, policy, side outcome, and length group.

    Each (policy, move_outcome, length_group) triple is one line: within a
    length group, games only drop out as they individually reach their own
    ending move, never because a different, longer-game group's games are
    silently blended in or out.
    """
    result = (
        data.groupby(
            ["policy", "move_outcome", "length_group", "move_number"], as_index=False
        )
        .agg(
            likelihood_mean=("prob", "mean"),
            likelihood_std=("prob", "std"),
            n_observations=("prob", "size"),
            n_games=("game_id", "nunique"),
        )
    )
    result["likelihood_se"] = result["likelihood_std"] / np.sqrt(result["n_observations"])
    result["likelihood_ci95"] = 1.96 * result["likelihood_se"]
    return result.sort_values(
        ["policy", "move_outcome", "length_group", "move_number"]
    ).reset_index(drop=True)


def aggregate_overall(data: pd.DataFrame) -> pd.DataFrame:
    """Mean LC0/PT likelihood by move and policy and side outcome, pooling
    every length group together (no length_group column in the grouping)."""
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


def winner_table(agg: pd.DataFrame) -> pd.DataFrame:
    """Pivot to one row per (move_outcome, length_group, move_number) with
    both models' means, plus which model is higher and by how much."""
    wide = agg.pivot_table(
        index=["move_outcome", "length_group", "move_number"],
        columns="policy",
        values="likelihood_mean",
    ).reset_index()
    wide = wide.dropna(subset=["LC0", "PT"])

    # Tie-break in favor of PT when the two means are exactly equal.
    pt_higher = wide["PT"] >= wide["LC0"]
    wide["higher_model"] = np.where(pt_higher, "PT", "LC0")
    wide["higher_likelihood"] = np.where(pt_higher, wide["PT"], wide["LC0"])
    wide = wide.rename(columns={"LC0": "likelihood_mean_LC0", "PT": "likelihood_mean_PT"})
    return wide.sort_values(["move_outcome", "length_group", "move_number"]).reset_index(drop=True)


def winner_table_overall(agg_overall: pd.DataFrame) -> pd.DataFrame:
    """Same as winner_table, but pooling every length group together (no
    length_group column in the index)."""
    wide = agg_overall.pivot_table(
        index=["move_outcome", "move_number"],
        columns="policy",
        values="likelihood_mean",
    ).reset_index()
    wide = wide.dropna(subset=["LC0", "PT"])

    pt_higher = wide["PT"] >= wide["LC0"]
    wide["higher_model"] = np.where(pt_higher, "PT", "LC0")
    wide["higher_likelihood"] = np.where(pt_higher, wide["PT"], wide["LC0"])
    wide = wide.rename(columns={"LC0": "likelihood_mean_LC0", "PT": "likelihood_mean_PT"})
    return wide.sort_values(["move_outcome", "move_number"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plotting: chart 1 -- LC0 and PT lines by length group
# ---------------------------------------------------------------------------

def _plot_length_group_panel(ax: plt.Axes, sub: pd.DataFrame) -> None:
    # Six lines: {LC0, PT} x {short, medium, long}. Each length group's line
    # is built only from games belonging to that group, so it only extends
    # as far along the move-number axis as those games actually go -- no
    # shared line ever crosses from one length group's games into another's.
    for label, lo, hi, linestyle in LENGTH_GROUPS:
        group = sub[sub["length_group"] == label].sort_values("move_number")
        if group.empty:
            continue

        lc0 = group[group["policy"] == "LC0"]
        pt = group[group["policy"] == "PT"]
        ax.plot(
            lc0["move_number"], lc0["likelihood_mean"],
            color=LC0_COLOR, linestyle=linestyle, linewidth=1.3,
            marker="o", markersize=3.0, zorder=2,
        )
        ax.plot(
            pt["move_number"], pt["likelihood_mean"],
            color=PT_COLOR, linestyle=linestyle, linewidth=1.3,
            marker="o", markersize=3.0, zorder=2,
        )

    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_by_length_group(agg: pd.DataFrame, output_path: Path, network: str) -> None:
    win = agg[agg["move_outcome"] == "win"]
    lose = agg[agg["move_outcome"] == "lose"]
    if win.empty or lose.empty:
        raise RuntimeError("Both win-side and lose-side observations are required.")

    max_move = int(agg["move_number"].max())

    fig, (ax_win, ax_lose) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, sharey=True, constrained_layout=True,
    )

    _plot_length_group_panel(ax_win, win)
    _plot_length_group_panel(ax_lose, lose)

    ax_win.set_ylabel("Win\nLikelihood")
    ax_lose.set_ylabel("Lose\nLikelihood")
    ax_lose.set_xlabel("Move number")
    ax_lose.set_xlim(0, max_move + 1)
    ax_lose.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))

    model_handles = [
        Line2D([0], [0], color=LC0_COLOR, linewidth=2.0, label="LC0"),
        Line2D([0], [0], color=PT_COLOR, linewidth=2.0, label="PT"),
    ]
    model_legend = ax_win.legend(
        handles=model_handles, title="Model", loc="upper left",
        fontsize=9, title_fontsize=9,
    )
    ax_win.add_artist(model_legend)



    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved -> {output_path}")


# ---------------------------------------------------------------------------
# Plotting: chart 1c -- LC0 and PT lines pooled across all length groups
# ---------------------------------------------------------------------------

def _plot_overall_panel(ax: plt.Axes, sub: pd.DataFrame) -> None:
    for policy, color in (("LC0", LC0_COLOR), ("PT", PT_COLOR)):
        series = sub[sub["policy"] == policy].sort_values("move_number")
        if series.empty:
            continue
        ax.plot(
            series["move_number"], series["likelihood_mean"],
            color=color, linewidth=1.5, marker="o", markersize=3.0, zorder=2,
        )
        ax.fill_between(
            series["move_number"],
            series["likelihood_mean"] - series["likelihood_ci95"],
            series["likelihood_mean"] + series["likelihood_ci95"],
            color=color, alpha=0.15, zorder=1, linewidth=0,
        )

    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_overall(agg_overall: pd.DataFrame, output_path: Path, network: str) -> None:
    win = agg_overall[agg_overall["move_outcome"] == "win"]
    lose = agg_overall[agg_overall["move_outcome"] == "lose"]
    if win.empty or lose.empty:
        raise RuntimeError("Both win-side and lose-side observations are required.")

    max_move = int(agg_overall["move_number"].max())

    fig, (ax_win, ax_lose) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, sharey=True, constrained_layout=True,
    )

    _plot_overall_panel(ax_win, win)
    _plot_overall_panel(ax_lose, lose)

    ax_win.set_ylabel("Win\nLikelihood")
    ax_lose.set_ylabel("Lose\nLikelihood")
    ax_lose.set_xlabel("Move number")
    ax_lose.set_xlim(0, max_move + 1)
    ax_lose.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))

    model_handles = [
        Line2D([0], [0], color=LC0_COLOR, linewidth=2.0, label="LC0"),
        Line2D([0], [0], color=PT_COLOR, linewidth=2.0, label="PT"),
    ]
    ax_win.legend(
        handles=model_handles, title="Model", loc="upper left",
        fontsize=9, title_fontsize=9,
    )

    fig.suptitle(f"Network: {network}  (all lengths pooled, shaded band = 95% CI)")

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved -> {output_path}")


# ---------------------------------------------------------------------------
# Plotting: chart 1d -- winner marker (higher of LC0/PT), lengths pooled
# ---------------------------------------------------------------------------

def _plot_winner_panel_overall(ax: plt.Axes, sub: pd.DataFrame) -> None:
    # Same visual language as plot_winner_marker/_plot_grid_cell: only the
    # higher of LC0's and PT's mean likelihood is drawn, as one line, with
    # the marker at each point colored by which model produced that value.
    # Unlike plot_winner_marker, this pools every length group into a single
    # line instead of one line per length group.
    sub = sub.sort_values("move_number")
    pt_higher = sub["higher_model"] == "PT"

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


def plot_winner_marker_overall(wt_overall: pd.DataFrame, output_path: Path, network: str) -> None:
    win = wt_overall[wt_overall["move_outcome"] == "win"]
    lose = wt_overall[wt_overall["move_outcome"] == "lose"]
    if win.empty or lose.empty:
        raise RuntimeError("Both win-side and lose-side observations are required.")

    max_move = int(wt_overall["move_number"].max())

    fig, (ax_win, ax_lose) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, sharey=True, constrained_layout=True,
    )

    _plot_winner_panel_overall(ax_win, win)
    _plot_winner_panel_overall(ax_lose, lose)

    ax_win.set_ylabel("Win\nLikelihood")
    ax_lose.set_ylabel("Lose\nLikelihood")
    ax_lose.set_xlabel("Move number")
    ax_lose.set_xlim(0, max_move + 1)
    ax_lose.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))

    marker_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=7,
               markerfacecolor="black", markeredgecolor="black", label="PT higher"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=7,
               markerfacecolor="white", markeredgecolor="black", label="LC0 higher"),
    ]
    ax_win.legend(handles=marker_handles, loc="upper left", fontsize=9)

    fig.suptitle(
        f"Network: {network}  ( ● black = PT higher, ○ white = LC0 higher)"
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved -> {output_path}")


# ---------------------------------------------------------------------------
# Plotting: chart 1b -- one subplot per (length group, outcome): PT/LC0
# lines with a 95% CI band, marker on whichever line is higher at each point
# ---------------------------------------------------------------------------

def _plot_grid_cell(ax: plt.Axes, sub: pd.DataFrame) -> None:
    # Same visual language as plot_winner_marker: only the higher of LC0's
    # and PT's mean likelihood is drawn, as one line, with the marker at
    # each point colored by which model produced that higher value.
    lc0 = sub[sub["policy"] == "LC0"].sort_values("move_number")
    pt = sub[sub["policy"] == "PT"].sort_values("move_number")

    both = pt.merge(
        lc0, on="move_number", suffixes=("_pt", "_lc0"), validate="one_to_one",
    )
    pt_higher = both["likelihood_mean_pt"] >= both["likelihood_mean_lc0"]
    higher_y = np.where(
        pt_higher, both["likelihood_mean_pt"], both["likelihood_mean_lc0"]
    )

    ax.plot(
        both["move_number"], higher_y,
        color="0.75", linestyle="-", linewidth=1.0, zorder=1,
    )
    ax.scatter(
        both.loc[pt_higher, "move_number"], higher_y[pt_higher],
        facecolors="black", edgecolors="black", s=20, zorder=2,
    )
    ax.scatter(
        both.loc[~pt_higher, "move_number"], higher_y[~pt_higher],
        facecolors="white", edgecolors="black", s=20, zorder=2, linewidths=1.0,
    )

    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_length_group_grid(agg: pd.DataFrame, output_path: Path, network: str) -> None:
    outcomes = [("win", "Winner moves only"), ("lose", "Loser moves only")]

    fig, axes = plt.subplots(
        len(LENGTH_GROUPS), len(outcomes),
        figsize=(13, 4.2 * len(LENGTH_GROUPS)), constrained_layout=True,
    )

    for row, (label, lo, hi, _linestyle) in enumerate(LENGTH_GROUPS):
        row_max_move = hi if hi is not None else int(
            agg.loc[agg["length_group"] == label, "move_number"].max()
        )
        for col, (outcome, outcome_title) in enumerate(outcomes):
            ax = axes[row, col]
            sub = agg[(agg["length_group"] == label) & (agg["move_outcome"] == outcome)]
            if sub.empty:
                ax.set_visible(False)
                continue
            _plot_grid_cell(ax, sub)
            ax.set_xlim(0, row_max_move + 1)

            if row == 0:
                ax.set_title(outcome_title, fontsize=12, fontweight="bold")
            if row == len(LENGTH_GROUPS) - 1:
                ax.set_xlabel("Move number")
            if col == 0:
                ax.set_ylabel("Likelihood")

    marker_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=7,
               markerfacecolor="black", markeredgecolor="black", label="PT higher"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=7,
               markerfacecolor="white", markeredgecolor="black", label="LC0 higher"),
    ]
    fig.legend(
        handles=marker_handles, loc="upper center", ncol=2,
        fontsize=9, bbox_to_anchor=(0.5, 1.04),
    )

    fig.suptitle(
        f"Network: {network}",
        y=1.08,
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved -> {output_path}")


# ---------------------------------------------------------------------------
# Plotting: chart 2 -- higher-of-the-two, marker colored by winner
# ---------------------------------------------------------------------------

def _plot_winner_panel(ax: plt.Axes, sub: pd.DataFrame) -> None:
    for label, lo, hi, linestyle in LENGTH_GROUPS:
        group = sub[sub["length_group"] == label].sort_values("move_number")
        if group.empty:
            continue
        group_color = LENGTH_GROUP_COLORS[label]
        ax.plot(
            group["move_number"], group["higher_likelihood"],
            color=group_color, linestyle=linestyle, linewidth=1.3,
            alpha=0.7, zorder=1,
        )
        pt_higher = group["higher_model"] == "PT"
        lc0_higher = ~pt_higher
        ax.scatter(
            group.loc[pt_higher, "move_number"], group.loc[pt_higher, "higher_likelihood"],
            facecolors="black", edgecolors=group_color, s=24, zorder=2, linewidths=1.2,
        )
        ax.scatter(
            group.loc[lc0_higher, "move_number"], group.loc[lc0_higher, "higher_likelihood"],
            facecolors="white", edgecolors=group_color, s=24, zorder=2, linewidths=1.2,
        )

    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_winner_marker(wt: pd.DataFrame, output_path: Path, network: str) -> None:
    win = wt[wt["move_outcome"] == "win"]
    lose = wt[wt["move_outcome"] == "lose"]
    if win.empty or lose.empty:
        raise RuntimeError("Both win-side and lose-side observations are required.")

    max_move = int(wt["move_number"].max())

    fig, (ax_win, ax_lose) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, sharey=True, constrained_layout=True,
    )

    _plot_winner_panel(ax_win, win)
    _plot_winner_panel(ax_lose, lose)

    ax_win.set_ylabel("Win\nLikelihood")
    ax_lose.set_ylabel("Lose\nLikelihood")
    ax_lose.set_xlabel("Move number")
    ax_lose.set_xlim(0, max_move + 1)
    ax_lose.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))


    fig.suptitle(
        f"Network: {network}  (● black = PT higher, ○ white = LC0 higher)"
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved -> {output_path}")


def run_for_network(
    network: str,
    files: list[str],
    external_results: dict[str, object] | None,
) -> None:
    data = build_data(files, network, external_results)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # agg = aggregate(data)
    # agg.insert(0, "network", network)
    # length_group_csv = OUT_DIR / f"likelihood_higher_model_inter_{network}_by_length_group.csv"
    # length_group_png = OUT_DIR / f"likelihood_higher_model_inter_{network}_by_length_group.png"
    # agg.to_csv(length_group_csv, index=False)
    # print(f"[table] saved -> {length_group_csv} ({len(agg):,} rows)")
    # plot_by_length_group(agg, length_group_png, network)

    # grid_png = OUT_DIR / f"likelihood_length_group_grid_inter_{network}.png"
    # plot_length_group_grid(agg, grid_png, network)

    agg_overall = aggregate_overall(data)

    # agg_overall_out = agg_overall.copy()
    # agg_overall_out.insert(0, "network", network)
    # overall_lines_csv = OUT_DIR / f"likelihood_overall_inter_{network}.csv"
    # overall_lines_png = OUT_DIR / f"likelihood_overall_inter_{network}.png"
    # agg_overall_out.to_csv(overall_lines_csv, index=False)
    # print(f"[table] saved -> {overall_lines_csv} ({len(agg_overall_out):,} rows)")
    # plot_overall(agg_overall, overall_lines_png, network)

    wt_overall = winner_table_overall(agg_overall)
    wt_overall.insert(0, "network", network)
    overall_csv = OUT_DIR / f"likelihood_winner_marker_inter_{network}_overall.csv"
    overall_png = OUT_DIR / f"likelihood_winner_marker_inter_{network}_overall.png"
    wt_overall.to_csv(overall_csv, index=False)
    print(f"[table] saved -> {overall_csv} ({len(wt_overall):,} rows)")
    plot_winner_marker_overall(wt_overall, overall_png, network)

    # wt = winner_table(agg)
    # wt.insert(0, "network", network)
    # winner_csv = OUT_DIR / f"likelihood_winner_marker_begin_{network}.csv"
    # wt.to_csv(winner_csv, index=False)
    # print(f"[table] saved -> {winner_csv} ({len(wt):,} rows)")

    # winner_png = OUT_DIR / f"likelihood_winner_marker_begin_{network}.png"
    # plot_winner_marker(wt, winner_png, network)

    summary = (
        data[["game_id", "length_group"]]
        .drop_duplicates()
        .groupby("length_group")["game_id"]
        .nunique()
    )
    print("[games per length group]")
    print(summary.to_string())


def main() -> None:
    external_results = load_external_results()
    files = sample_common_files()
    for network in PT_STEMS:
        print(f"\n=== {network} ({PT_STEMS[network]}) ===")
        run_for_network(network, files, external_results)


if __name__ == "__main__":
    main()
