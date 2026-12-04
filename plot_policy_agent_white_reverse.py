from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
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
# No cutoff on how far back from the end of the game we look: every ply
# present in the sampled games is included, however few games back it at
# the tail (i.e. however far before the end of their own game).

OUT_DIR = Path("/home/hail/chess_pt/figures")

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


# ---------------------------------------------------------------------------
# File and result helpers (unchanged from plot_policy.py)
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
#
# Two things this file does differently from plot_policy.py:
# 1. Instead of indexing each row by ``move_number`` counted forward from the
#    start of the game (1, 2, 3, ...), every row is indexed by
#    ``moves_before_end`` -- how many plies before that game's own last ply
#    the row is. The last ply of every game is 0 ("endgame"), the one before
#    it is 1 (displayed as "-1"), the one before that is 2 (displayed as
#    "-2"), and so on. This aligns games of different lengths at their ending
#    instead of at their opening, which is the point of the reverse view.
# 2. The agent under study always plays White, so only White's moves are
#    kept (Black's moves are dropped entirely instead of being folded in as
#    the "other" outcome), and "win"/"lose" is just that game's own final
#    result.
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
    # No cutoff: every ply present in the source files is kept.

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

    # move_ply is 0-indexed, so the game's last ply is num_ply - 1.
    # moves_before_end == 0 at that last ply, 1 at the ply before it, etc.
    merged["moves_before_end"] = (num_ply - 1) - merged["move_ply"]
    merged["move_side"] = np.where(
        merged["move_ply"] % 2 == 0,
        "white",
        "black",
    )
    merged = merged[merged["move_side"] == "white"]
    if merged.empty:
        return merged
    merged["move_outcome"] = np.where(final_result == "white", "win", "lose")
    merged["length_group"] = length_group_for(num_ply)

    long = pd.melt(
        merged,
        id_vars=["game_id", "moves_before_end", "move_outcome", "length_group"],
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
        f"rows={len(data):,} max_moves_before_end={data['moves_before_end'].max()}"
    )
    return data


def aggregate(data: pd.DataFrame) -> pd.DataFrame:
    """Mean LC0/PT likelihood by moves_before_end, policy, side outcome, and
    length group. See module docstring for what moves_before_end means."""
    result = (
        data.groupby(
            ["policy", "move_outcome", "length_group", "moves_before_end"],
            as_index=False,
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
        ["policy", "move_outcome", "length_group", "moves_before_end"]
    ).reset_index(drop=True)


def aggregate_overall(data: pd.DataFrame) -> pd.DataFrame:
    """Mean LC0/PT likelihood by moves_before_end and policy and side
    outcome, pooling every length group together."""
    result = (
        data.groupby(["policy", "move_outcome", "moves_before_end"], as_index=False)
        .agg(
            likelihood_mean=("prob", "mean"),
            likelihood_std=("prob", "std"),
            n_observations=("prob", "size"),
            n_games=("game_id", "nunique"),
        )
    )
    result["likelihood_se"] = result["likelihood_std"] / np.sqrt(result["n_observations"])
    result["likelihood_ci95"] = 1.96 * result["likelihood_se"]
    return result.sort_values(["policy", "move_outcome", "moves_before_end"]).reset_index(
        drop=True
    )


def winner_table_overall(agg_overall: pd.DataFrame) -> pd.DataFrame:
    """Pivot to one row per (move_outcome, moves_before_end) with both
    models' means, plus which model is higher and by how much."""
    wide = agg_overall.pivot_table(
        index=["move_outcome", "moves_before_end"],
        columns="policy",
        values="likelihood_mean",
    ).reset_index()
    wide = wide.dropna(subset=["LC0", "PT"])

    # Tie-break in favor of PT when the two means are exactly equal.
    pt_higher = wide["PT"] >= wide["LC0"]
    wide["higher_model"] = np.where(pt_higher, "PT", "LC0")
    wide["higher_likelihood"] = np.where(pt_higher, wide["PT"], wide["LC0"])
    wide = wide.rename(columns={"LC0": "likelihood_mean_LC0", "PT": "likelihood_mean_PT"})
    return wide.sort_values(["move_outcome", "moves_before_end"]).reset_index(drop=True)


def winner_table(agg: pd.DataFrame) -> pd.DataFrame:
    """Same as winner_table_overall, but keeping length_group in the index."""
    wide = agg.pivot_table(
        index=["move_outcome", "length_group", "moves_before_end"],
        columns="policy",
        values="likelihood_mean",
    ).reset_index()
    wide = wide.dropna(subset=["LC0", "PT"])

    pt_higher = wide["PT"] >= wide["LC0"]
    wide["higher_model"] = np.where(pt_higher, "PT", "LC0")
    wide["higher_likelihood"] = np.where(pt_higher, wide["PT"], wide["LC0"])
    wide = wide.rename(columns={"LC0": "likelihood_mean_LC0", "PT": "likelihood_mean_PT"})
    return wide.sort_values(
        ["move_outcome", "length_group", "moves_before_end"]
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Shared x-axis helpers: values on the axis stay plain, ascending integers
# (0, 1, 2, ...) so everything downstream (sorting, xlim, locators) works as
# normal; only the tick *labels* are rewritten as "endgame", "-1", "-2", ...
# ---------------------------------------------------------------------------

def _moves_before_end_formatter(value: float, _pos: int) -> str:
    n = int(round(value))
    return "endgame" if n == 0 else f"-{n}"


def _style_reverse_xaxis(ax: plt.Axes, max_moves_before_end: int) -> None:
    ax.set_xlim(-1, max_moves_before_end + 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))
    ax.xaxis.set_major_formatter(FuncFormatter(_moves_before_end_formatter))


# ---------------------------------------------------------------------------
# Plotting: winner marker, pooled across all length groups
# ---------------------------------------------------------------------------

def _plot_winner_panel_overall(ax: plt.Axes, sub: pd.DataFrame) -> None:
    # Only the higher of LC0's and PT's mean likelihood is drawn, as one
    # line, with the marker at each point colored by which model produced
    # that value.
    sub = sub.sort_values("moves_before_end")
    pt_higher = sub["higher_model"] == "PT"

    ax.plot(
        sub["moves_before_end"], sub["higher_likelihood"],
        color="0.6", linestyle="-", linewidth=1.2, zorder=1,
    )
    ax.scatter(
        sub.loc[pt_higher, "moves_before_end"], sub.loc[pt_higher, "higher_likelihood"],
        facecolors="black", edgecolors="black", s=26, zorder=2,
    )
    ax.scatter(
        sub.loc[~pt_higher, "moves_before_end"], sub.loc[~pt_higher, "higher_likelihood"],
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

    max_moves_before_end = int(wt_overall["moves_before_end"].max())

    fig, (ax_win, ax_lose) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, sharey=True, constrained_layout=True,
    )

    _plot_winner_panel_overall(ax_win, win)
    _plot_winner_panel_overall(ax_lose, lose)

    ax_win.set_ylabel("Win\nLikelihood")
    ax_lose.set_ylabel("Lose\nLikelihood")
    ax_lose.set_xlabel("Moves before end of game")
    _style_reverse_xaxis(ax_lose, max_moves_before_end)

    marker_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=7,
               markerfacecolor="black", markeredgecolor="black", label="PT higher"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=7,
               markerfacecolor="white", markeredgecolor="black", label="LC0 higher"),
    ]
    ax_win.legend(handles=marker_handles, loc="upper left", fontsize=9)

    fig.suptitle(
        f"Network: {network}  ( "
        f"● black = PT higher, ○ white = LC0 higher)"
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved -> {output_path}")


# ---------------------------------------------------------------------------
# Plotting: one subplot per (length group, outcome), same winner-marker style
# ---------------------------------------------------------------------------

def _plot_grid_cell(ax: plt.Axes, sub: pd.DataFrame) -> None:
    lc0 = sub[sub["policy"] == "LC0"].sort_values("moves_before_end")
    pt = sub[sub["policy"] == "PT"].sort_values("moves_before_end")

    both = pt.merge(
        lc0, on="moves_before_end", suffixes=("_pt", "_lc0"), validate="one_to_one",
    )
    pt_higher = both["likelihood_mean_pt"] >= both["likelihood_mean_lc0"]
    higher_y = np.where(
        pt_higher, both["likelihood_mean_pt"], both["likelihood_mean_lc0"]
    )

    ax.plot(
        both["moves_before_end"], higher_y,
        color="0.75", linestyle="-", linewidth=1.0, zorder=1,
    )
    ax.scatter(
        both.loc[pt_higher, "moves_before_end"], higher_y[pt_higher],
        facecolors="black", edgecolors="black", s=20, zorder=2,
    )
    ax.scatter(
        both.loc[~pt_higher, "moves_before_end"], higher_y[~pt_higher],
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
        group_rows = agg.loc[agg["length_group"] == label, "moves_before_end"]
        if group_rows.empty:
            for col in range(len(outcomes)):
                axes[row, col].set_visible(False)
            continue
        row_max_moves_before_end = int(group_rows.max())

        for col, (outcome, outcome_title) in enumerate(outcomes):
            ax = axes[row, col]
            sub = agg[(agg["length_group"] == label) & (agg["move_outcome"] == outcome)]
            if sub.empty:
                ax.set_visible(False)
                continue
            _plot_grid_cell(ax, sub)
            _style_reverse_xaxis(ax, row_max_moves_before_end)

            if row == 0:
                ax.set_title(outcome_title, fontsize=12, fontweight="bold")
            if row == len(LENGTH_GROUPS) - 1:
                ax.set_xlabel("Moves before end of game")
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
        f"Network: {network} ",
        y=1.08,
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved -> {output_path}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_for_network(
    network: str,
    files: list[str],
    external_results: dict[str, object] | None,
) -> None:
    data = build_data(files, network, external_results)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    agg = aggregate(data)
    grid_png = OUT_DIR / f"likelihood_length_group_grid_agent_white_reverse_inter_{network}.png"
    plot_length_group_grid(agg, grid_png, network)

    agg_overall = aggregate_overall(data)
    wt_overall = winner_table_overall(agg_overall)
    wt_overall.insert(0, "network", network)
    overall_csv = OUT_DIR / f"likelihood_winner_marker_agent_white_reverse_inter_{network}_overall.csv"
    overall_png = OUT_DIR / f"likelihood_winner_marker_agent_white_reverse_inter_{network}_overall.png"
    wt_overall.to_csv(overall_csv, index=False)
    print(f"[table] saved -> {overall_csv} ({len(wt_overall):,} rows)")
    plot_winner_marker_overall(wt_overall, overall_png, network)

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
