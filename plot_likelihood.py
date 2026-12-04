from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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
MAX_MOVE_INDEX = 60  # move_ply 0..59

OUT_DIR = Path("/home/hail/chess_pt/figures")

# Per-game result stored inside each BEGIN_TOP/{game_id}.csv:
# - Set to an exact column name, e.g. "result"; or
# - leave as None to try RESULT_COLUMN_CANDIDATES in order.
RESULT_COLUMN: str | None = None
RESULT_COLUMN_CANDIDATES = ("result", "game_result", "outcome", "winner")

# Optional alternative: one external table with game_id and final result.
# Example: Path("/media/hail/HDD/HDD/exp_game_results.csv")
GAME_RESULTS_CSV: Path | None = None
GAME_RESULTS_GAME_ID_COLUMN = "game_id"
GAME_RESULTS_RESULT_COLUMN = "result"

EXCLUDE_DRAWS = True
CI95_Z = 1.96
OUTPUT_VARIANT = "ci95"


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
    required_top = {"game_id", "move_ply"}
    missing_top = required_top - set(top.columns)
    if missing_top:
        raise KeyError(f"Missing columns {sorted(missing_top)} in {top_path}")

    final_result = final_result_for_game(top, external_results)
    if final_result == "draw" and EXCLUDE_DRAWS:
        return pd.DataFrame()

    policy = pd.read_csv(
        policy_path,
        usecols=["game_id", "move_ply", "prob(PT)"],
    )

    top = top[["game_id", "move_ply"]].copy()
    top["move_ply"] = pd.to_numeric(top["move_ply"], errors="coerce")
    policy["move_ply"] = pd.to_numeric(policy["move_ply"], errors="coerce")
    policy["prob(PT)"] = pd.to_numeric(policy["prob(PT)"], errors="coerce")

    top = top.dropna(subset=["game_id", "move_ply"])
    policy = policy.dropna(subset=["game_id", "move_ply", "prob(PT)"])
    top["move_ply"] = top["move_ply"].astype(int)
    policy["move_ply"] = policy["move_ply"].astype(int)

    top = top[top["move_ply"] < MAX_MOVE_INDEX]
    policy = policy[policy["move_ply"] < MAX_MOVE_INDEX]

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
    if not merged["prob(PT)"].between(0.0, 1.0).all():
        raise ValueError(f"prob(PT) outside [0, 1] in {policy_path}")

    merged["move_number"] = merged["move_ply"] + 1
    merged["move_side"] = np.where(
        merged["move_ply"] % 2 == 0,
        "white",
        "black",
    )
    merged["final_result"] = final_result

    if final_result == "draw":
        merged["move_outcome"] = "draw"
    else:
        merged["move_outcome"] = np.where(
            merged["move_side"] == final_result,
            "win",
            "lose",
        )
    return merged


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
        f"moves={len(data):,} "
        f"outcomes={data['move_outcome'].value_counts().to_dict()}"
    )
    return data


def aggregate(data: pd.DataFrame) -> pd.DataFrame:
    """Mean PT likelihood and pointwise 95% CI by move and side outcome."""
    result = (
        data.groupby(["move_outcome", "move_number"], as_index=False)
        .agg(
            pt_likelihood_mean=("prob(PT)", "mean"),
            pt_likelihood_std=("prob(PT)", "std"),
            n_observations=("prob(PT)", "size"),
            n_games=("game_id", "nunique"),
            zero_frac=("prob(PT)", lambda values: float((values == 0).mean())),
        )
    )
    result["pt_likelihood_se"] = (
        result["pt_likelihood_std"]
        / np.sqrt(result["n_observations"])
    )
    result["pt_likelihood_ci95"] = (
        CI95_Z * result["pt_likelihood_se"]
    )
    result["likelihood_method"] = "arithmetic_mean_including_zero"
    result["error_bar"] = "pointwise_95pct_ci"
    return result.sort_values(["move_outcome", "move_number"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_win_loss(agg: pd.DataFrame, output_path: Path) -> None:
    win = agg[agg["move_outcome"] == "win"].sort_values("move_number")
    lose = agg[agg["move_outcome"] == "lose"].sort_values("move_number")
    if win.empty or lose.empty:
        raise RuntimeError("Both win-side and lose-side observations are required.")

    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)

    win_ci95 = win["pt_likelihood_ci95"]
    lose_ci95 = lose["pt_likelihood_ci95"]

    ax.errorbar(
        win["move_number"],
        win["pt_likelihood_mean"],
        yerr=win_ci95,
        color="black",
        linestyle="-",
        linewidth=1.6,
        marker="o",
        markersize=5.0,
        markerfacecolor="black",
        markeredgecolor="black",
        elinewidth=0.8,
        capsize=2,
        label="Win",
    )
    ax.errorbar(
        lose["move_number"],
        lose["pt_likelihood_mean"],
        yerr=lose_ci95,
        color="black",
        linestyle="--",
        linewidth=1.4,
        marker="o",
        markersize=5.0,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=1.2,
        elinewidth=0.8,
        capsize=2,
        label="Lose",
    )

    ax.set_xlabel("Move index (ply)")
    ax.set_ylabel("Likelihood")
    ax.set_xlim(0.5, MAX_MOVE_INDEX + 0.5)

    # Keep the CI unchanged, but zoom the y-axis to the observed mean±CI range
    # so a statistically narrow interval remains visible.
    lower = min(
        float((win["pt_likelihood_mean"] - win_ci95).min()),
        float((lose["pt_likelihood_mean"] - lose_ci95).min()),
    )
    upper = max(
        float((win["pt_likelihood_mean"] + win_ci95).max()),
        float((lose["pt_likelihood_mean"] + lose_ci95).max()),
    )
    if np.isfinite(lower) and np.isfinite(upper):
        padding = max(0.005, (upper - lower) * 0.15)
        y_min = max(0.0, lower - padding)
        y_max = min(1.0, upper + padding)
        if y_max <= y_min:
            y_max = min(1.0, y_min + 0.02)
        ax.set_ylim(y_min, y_max)
    else:
        ax.set_ylim(0.0, 1.0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=9)

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved -> {output_path}")


def run_for_network(
    network: str,
    files: list[str],
    external_results: dict[str, object] | None,
) -> None:
    data = build_data(files, network, external_results)
    agg = aggregate(data)
    agg.insert(0, "network", network)
    agg.insert(1, "run_tag", PT_STEMS[network])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = OUT_DIR / (
        f"pt_likelihood_win_loss_inter_{network}_{OUTPUT_VARIANT}.csv"
    )
    output_png = OUT_DIR / (
        f"pt_likelihood_win_loss_inter_{network}_{OUTPUT_VARIANT}.png"
    )

    agg.to_csv(output_csv, index=False)
    print(f"[table] saved -> {output_csv} ({len(agg):,} rows)")
    plot_win_loss(agg, output_png)


def main() -> None:
    external_results = load_external_results()
    files = sample_common_files()
    for network in PT_STEMS:
        print(f"\n=== {network} ({PT_STEMS[network]}) ===")
        run_for_network(network, files, external_results)


if __name__ == "__main__":
    main()