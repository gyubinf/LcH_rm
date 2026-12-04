from __future__ import annotations

import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


BEGIN_TOP = Path("/home/hail/HDD/inter_mid")
POLICY_TABLE_ROOT = Path("/home/hail/HDD/inter_policy_table")

# Keep the displayed/output name short, while retaining the run-specific tag
# needed to resolve the actual policy-table directory.
PT_STEMS = {
    "48x5": "20260722_lr1e-4.pb.gz",
    "128x10": "20260801_lr1e-4.pb.gz",
    "192x16": "20260801_lr1e-4.pb.gz",
    "256x20": "20260801_lr1e-4.pb.gz",
}

N_GAMES = 3000
SEED = 42
MAX_MOVE_INDEX = 60  # sequential actions 1..60, i.e. move_ply 0..59

OUT_DIR = Path("/home/hail/chess_pt/figures")
OUTPUT_VARIANT = "colored_ci95"

LC0_COLOR = "#4C72B0"  # LC0: blue, filled circle, solid line
PT_COLOR = "#DD8452"   # PT: orange, open circle, dashed line
WINRATE_COLOR = "0.65"

SIZE_MIN = 15.0
SIZE_MAX = 260.0
MODEL_OFFSET = 0.22
CI95_Z = 1.96


def csv_filenames(directory: Path) -> set[str]:
    """Return CSV basenames in a directory."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    return {path.name for path in directory.iterdir() if path.suffix.lower() == ".csv"}


def full_pt_stem(network: str) -> str:
    """Return the on-disk directory stem for a short network name."""
    return f"{network}_{PT_STEMS[network]}"


def sample_common_files() -> list[str]:
    """Sample one shared set of games available for every network."""
    common = csv_filenames(BEGIN_TOP)
    for network in PT_STEMS:
        common &= csv_filenames(POLICY_TABLE_ROOT / full_pt_stem(network))

    common_files = sorted(common)
    if not common_files:
        raise RuntimeError("No CSV filename is shared by the top data and all PT networks.")

    sample_size = min(N_GAMES, len(common_files))
    rng = random.Random(SEED)
    files = rng.sample(common_files, sample_size)

    print(
        f"[sample] common_games={len(common_files):,} "
        f"sampled_games={len(files):,} seed={SEED}"
    )
    return files


def _read_one_game(filename: str, network: str) -> pd.DataFrame:
    """Read and merge top/policy rows for one game with validation."""
    top_path = BEGIN_TOP / filename
    policy_path = POLICY_TABLE_ROOT / full_pt_stem(network) / filename

    top = pd.read_csv(
        top_path,
        usecols=["game_id", "move_ply", "winrate"],
    )
    policy = pd.read_csv(
        policy_path,
        usecols=["game_id", "move_ply", "prob(lc0)", "prob(PT)"],
    )

    for frame in (top, policy):
        frame["move_ply"] = pd.to_numeric(frame["move_ply"], errors="coerce")

    top["winrate"] = pd.to_numeric(top["winrate"], errors="coerce")
    policy["prob(lc0)"] = pd.to_numeric(policy["prob(lc0)"], errors="coerce")
    policy["prob(PT)"] = pd.to_numeric(policy["prob(PT)"], errors="coerce")

    top = top.dropna(subset=["game_id", "move_ply", "winrate"]).copy()
    policy = policy.dropna(
        subset=["game_id", "move_ply", "prob(lc0)", "prob(PT)"]
    ).copy()

    top["move_ply"] = top["move_ply"].astype(int)
    policy["move_ply"] = policy["move_ply"].astype(int)

    top = top[top["move_ply"] < MAX_MOVE_INDEX]
    policy = policy[policy["move_ply"] < MAX_MOVE_INDEX]
    if top.empty or policy.empty:
        return pd.DataFrame()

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

    if not merged["winrate"].between(0.0, 1.0).all():
        raise ValueError(f"winrate outside [0, 1] in {top_path}")
    for column in ("prob(lc0)", "prob(PT)"):
        if not merged[column].between(0.0, 1.0).all():
            raise ValueError(f"{column} outside [0, 1] in {policy_path}")

    return merged


def build_data(files: list[str], network: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build merged wide data and policy-long data for one network."""
    frames: list[pd.DataFrame] = []
    for filename in files:
        merged = _read_one_game(filename, network)
        if not merged.empty:
            frames.append(merged)

    if not frames:
        raise RuntimeError(f"No usable rows for network: {network}")

    wide = pd.concat(frames, ignore_index=True)

    # Each White or Black action is one ply and receives its own x position.
    # move_ply is zero-based in the source, so add one for a readable 1..T axis.
    wide["move_number"] = wide["move_ply"] + 1

    long = pd.melt(
        wide,
        id_vars=["game_id", "move_ply", "move_number", "winrate"],
        value_vars=["prob(lc0)", "prob(PT)"],
        var_name="policy",
        value_name="prob",
    )
    long["policy"] = long["policy"].map(
        {"prob(lc0)": "LC0", "prob(PT)": "PT"}
    )

    print(
        f"[data:{network}] used_games={wide['game_id'].nunique():,} "
        f"wide_rows={len(wide):,} long_rows={len(long):,}"
    )
    return wide, long


def aggregate(wide: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Aggregate winrate and human-move probability by policy and move index.

    The marker likelihood is the arithmetic mean of p(a_human | state), with
    zero probabilities retained. This directly estimates the average probability
    assigned to the observed human move and avoids the upward bias caused by
    dropping zero-probability observations before taking logarithms.
    """
    keys = ["policy", "move_number"]

    likelihood = (
        long.groupby(keys, as_index=False)
        .agg(
            likelihood=("prob", "mean"),
            likelihood_std=("prob", "std"),
            n_observations=("prob", "size"),
            n_games=("game_id", "nunique"),
            zero_frac=("prob", lambda values: float((values == 0).mean())),
        )
    )
    likelihood["likelihood_se"] = (
        likelihood["likelihood_std"]
        / np.sqrt(likelihood["n_observations"])
    )
    likelihood["likelihood_ci95"] = (
        CI95_Z * likelihood["likelihood_se"]
    )

    # Use the wide table so each observed game/ply contributes once, not once per policy.
    winrate = (
        wide.groupby("move_number", as_index=False)
        .agg(
            winrate=("winrate", "mean"),
            winrate_std=("winrate", "std"),
            winrate_n_observations=("winrate", "size"),
            winrate_n_games=("game_id", "nunique"),
        )
    )
    winrate["winrate_se"] = (
        winrate["winrate_std"]
        / np.sqrt(winrate["winrate_n_observations"])
    )
    winrate["winrate_ci95"] = CI95_Z * winrate["winrate_se"]

    # PT and LC0 evaluate the same human move in the same game/state.
    # Compute uncertainty from paired per-row differences.
    delta_raw = wide[
        ["game_id", "move_number", "prob(PT)", "prob(lc0)"]
    ].copy()
    delta_raw["likelihood_delta"] = (
        delta_raw["prob(PT)"] - delta_raw["prob(lc0)"]
    )
    likelihood_delta = (
        delta_raw.groupby("move_number", as_index=False)
        .agg(
            likelihood_delta=("likelihood_delta", "mean"),
            likelihood_delta_std=("likelihood_delta", "std"),
            likelihood_delta_n=("likelihood_delta", "size"),
            likelihood_delta_n_games=("game_id", "nunique"),
        )
    )
    likelihood_delta["likelihood_delta_se"] = (
        likelihood_delta["likelihood_delta_std"]
        / np.sqrt(likelihood_delta["likelihood_delta_n"])
    )
    likelihood_delta["likelihood_delta_ci95"] = (
        CI95_Z * likelihood_delta["likelihood_delta_se"]
    )

    result = likelihood.merge(winrate, on="move_number", how="inner")
    result = result.merge(likelihood_delta, on="move_number", how="left")
    result["likelihood_method"] = "arithmetic_mean_including_zero"
    result["error_bar"] = "pointwise_95pct_ci"
    result["delta_error_bar"] = "paired_pointwise_95pct_ci"
    return result.sort_values(["policy", "move_number"]).reset_index(drop=True)


def likelihood_to_size(likelihood: pd.Series | np.ndarray) -> np.ndarray:
    """Map likelihood in [0, 1] linearly to marker area in points squared."""
    values = np.asarray(likelihood, dtype=float)
    return SIZE_MIN + (SIZE_MAX - SIZE_MIN) * np.clip(values, 0.0, 1.0)


def split_policy(agg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lc0 = agg[agg["policy"] == "LC0"].sort_values("move_number")
    pt = agg[agg["policy"] == "PT"].sort_values("move_number")
    return lc0, pt


def add_legends(ax: plt.Axes, include_winrate_line: bool) -> None:
    model_handles: list[Line2D] = []
    if include_winrate_line:
        model_handles.append(
            Line2D(
                [0], [0], color=WINRATE_COLOR, linewidth=1.6,
                label="Win probability",
            )
        )
    model_handles.extend(
        [
            Line2D(
                [0], [0], marker="o", linestyle="none", markersize=7,
                markerfacecolor=LC0_COLOR, markeredgecolor=LC0_COLOR, label="LC0",
            ),
            Line2D(
                [0], [0], marker="o", linestyle="none", markersize=7,
                markerfacecolor="none", markeredgecolor=PT_COLOR,
                markeredgewidth=1.4, label="PT",
            ),
        ]
    )
    model_legend = ax.legend(
        handles=model_handles,
        title="Encoding",
        loc="upper right",
        fontsize=9,
        title_fontsize=9,
    )
    ax.add_artist(model_legend)

    size_values = [0.1, 0.5, 0.9]
    size_handles = [
        ax.scatter(
            [], [],
            s=likelihood_to_size(np.array([value]))[0],
            facecolors="none",
            edgecolors="0.35",
            linewidths=1.0,
        )
        for value in size_values
    ]
    ax.legend(
        size_handles,
        [f"{value:.1f}" for value in size_values],
        title="Likelihood",
        loc="lower right",
        fontsize=8,
        title_fontsize=9,
        labelspacing=0.8,
    )


def style_winrate_axes(ax: plt.Axes) -> None:
    ax.set_ylabel("Win probability")
    ax.set_xlim(0.5, MAX_MOVE_INDEX + 0.5)
    ax.set_ylim(0.0, 1.0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


def add_winrate_ci(ax: plt.Axes, agg: pd.DataFrame) -> None:
    """Draw one centered pointwise 95% CI for mean win probability per move."""
    winrate = (
        agg[["move_number", "winrate", "winrate_ci95"]]
        .drop_duplicates("move_number")
        .sort_values("move_number")
    )
    ax.errorbar(
        winrate["move_number"],
        winrate["winrate"],
        yerr=winrate["winrate_ci95"],
        fmt="none",
        ecolor=WINRATE_COLOR,
        elinewidth=0.9,
        capsize=2,
        alpha=0.85,
        label="Win probability",
        zorder=1,
    )


def plot_likelihood_lines(ax: plt.Axes, lc0: pd.DataFrame, pt: pd.DataFrame) -> None:
    """Plot model means with pointwise 95% confidence intervals."""
    lc0_ci95 = lc0["likelihood_ci95"]
    pt_ci95 = pt["likelihood_ci95"]

    ax.errorbar(
        lc0["move_number"],
        lc0["likelihood"],
        yerr=lc0_ci95,
        color=LC0_COLOR,
        ecolor=LC0_COLOR,
        linestyle="-",
        linewidth=1.6,
        marker="o",
        markersize=4.5,
        markerfacecolor=LC0_COLOR,
        markeredgecolor=LC0_COLOR,
        elinewidth=0.8,
        capsize=2,
        label="LC0",
        zorder=2,
    )
    ax.errorbar(
        pt["move_number"],
        pt["likelihood"],
        yerr=pt_ci95,
        color=PT_COLOR,
        ecolor=PT_COLOR,
        linestyle="--",
        linewidth=1.4,
        marker="o",
        markersize=4.5,
        markerfacecolor="white",
        markeredgecolor=PT_COLOR,
        markeredgewidth=1.1,
        elinewidth=0.8,
        capsize=2,
        label="PT",
        zorder=3,
    )

    ax.set_ylabel("Likelihood")
    ax.set_xlim(0.5, MAX_MOVE_INDEX + 0.5)

    # Preserve the CI values but zoom the likelihood panel so narrow intervals
    # remain visible instead of disappearing on a fixed 0..1 axis.
    lower = min(
        float((lc0["likelihood"] - lc0_ci95).min()),
        float((pt["likelihood"] - pt_ci95).min()),
    )
    upper = max(
        float((lc0["likelihood"] + lc0_ci95).max()),
        float((pt["likelihood"] + pt_ci95).max()),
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


def plot_likelihood_delta(ax: plt.Axes, lc0: pd.DataFrame, pt: pd.DataFrame) -> None:
    """Plot paired mean PT-LC0 delta with its pointwise 95% CI."""
    delta = lc0[
        ["move_number", "likelihood_delta", "likelihood_delta_ci95"]
    ].drop_duplicates("move_number").sort_values("move_number")

    ax.axhline(0.0, color="0.55", linestyle=":", linewidth=1.2, zorder=1)
    ax.errorbar(
        delta["move_number"],
        delta["likelihood_delta"],
        yerr=delta["likelihood_delta_ci95"],
        color="black",
        linestyle="-",
        linewidth=1.5,
        marker="o",
        markersize=4.0,
        elinewidth=0.8,
        capsize=2,
        label=r"$\Delta\ell_t = \ell_t^{PT} - \ell_t^{LC0}$",
        zorder=2,
    )

    max_abs = float(
        np.maximum(
            np.abs(delta["likelihood_delta"] - delta["likelihood_delta_ci95"]),
            np.abs(delta["likelihood_delta"] + delta["likelihood_delta_ci95"]),
        ).max()
    )
    limit = min(1.0, max(0.02, max_abs * 1.15))
    ax.set_xlabel("Move index (ply)")
    ax.set_ylabel(r"$\Delta\ell_t$")
    ax.set_xlim(0.5, MAX_MOVE_INDEX + 0.5)
    ax.set_ylim(-limit, limit)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=9)


def plot_scatter(agg: pd.DataFrame, output_path: Path, network: str) -> None:
    fig, (ax, ax_likelihood, ax_delta) = plt.subplots(
        3,
        1,
        figsize=(14, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0, 0.8]},
        constrained_layout=True,
    )
    lc0, pt = split_policy(agg)

    add_winrate_ci(ax, agg)

    ax.scatter(
        lc0["move_number"] - MODEL_OFFSET,
        lc0["winrate"],
        s=likelihood_to_size(lc0["likelihood"]),
        facecolors=LC0_COLOR,
        edgecolors=LC0_COLOR,
        linewidths=0.0,
        alpha=0.85,
        marker="o",
        zorder=2,
    )
    ax.scatter(
        pt["move_number"] + MODEL_OFFSET,
        pt["winrate"],
        s=likelihood_to_size(pt["likelihood"]),
        facecolors="none",
        edgecolors=PT_COLOR,
        linewidths=1.4,
        alpha=0.95,
        marker="o",
        zorder=3,
    )

    style_winrate_axes(ax)
    add_legends(ax, include_winrate_line=True)
    plot_likelihood_lines(ax_likelihood, lc0, pt)
    plot_likelihood_delta(ax_delta, lc0, pt)
    fig.suptitle(
        "Win probability, human-move likelihood, and likelihood difference\n"
        f"Scatter version (Network: {network})"
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot:scatter] saved -> {output_path}")


def plot_line(agg: pd.DataFrame, output_path: Path, network: str) -> None:
    fig, (ax, ax_likelihood, ax_delta) = plt.subplots(
        3,
        1,
        figsize=(14, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0, 0.8]},
        constrained_layout=True,
    )
    lc0, pt = split_policy(agg)

    add_winrate_ci(ax, agg)

    ax.plot(
        lc0["move_number"] - MODEL_OFFSET,
        lc0["winrate"],
        color=LC0_COLOR,
        linestyle="-",
        linewidth=1.4,
        marker="o",
        markersize=4.5,
        markerfacecolor=LC0_COLOR,
        markeredgecolor=LC0_COLOR,
        label="LC0",
        zorder=2,
    )
    ax.plot(
        pt["move_number"] + MODEL_OFFSET,
        pt["winrate"],
        color=PT_COLOR,
        linestyle="--",
        linewidth=1.2,
        marker="o",
        markersize=4.5,
        markerfacecolor="white",
        markeredgecolor=PT_COLOR,
        markeredgewidth=1.1,
        label="PT",
        zorder=3,
    )

    style_winrate_axes(ax)
    ax.legend(loc="upper right", fontsize=9)
    plot_likelihood_lines(ax_likelihood, lc0, pt)
    plot_likelihood_delta(ax_delta, lc0, pt)
    fig.suptitle(
        "Win probability, human-move likelihood, and likelihood difference\n"
        f"Line version (Network: {network})"
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot:line] saved -> {output_path}")


def run_for_network(network: str, files: list[str]) -> None:
    wide, long = build_data(files, network)
    agg = aggregate(wide, long)
    agg.insert(0, "network", network)
    agg.insert(1, "run_tag", PT_STEMS[network])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = OUT_DIR / (
        f"policy_likelihood_inter_{network}_{OUTPUT_VARIANT}.csv"
    )
    output_scatter = OUT_DIR / (
        f"policy_likelihood_inter_{network}_{OUTPUT_VARIANT}_scatter.png"
    )
    output_line = OUT_DIR / (
        f"policy_likelihood_inter_{network}_{OUTPUT_VARIANT}_line.png"
    )

    agg.to_csv(output_csv, index=False)
    print(f"[table] saved -> {output_csv} ({len(agg):,} rows)")

    plot_scatter(agg, output_scatter, network)
    plot_line(agg, output_line, network)

    summary = agg.groupby("policy").agg(
        mean_likelihood=("likelihood", "mean"),
        mean_zero_frac=("zero_frac", "mean"),
        min_games_per_move=("n_games", "min"),
    )
    print(summary)


def main() -> None:
    files = sample_common_files()
    for network in PT_STEMS:
        print(f"\n=== {network} ({PT_STEMS[network]}) ===")
        run_for_network(network, files)


if __name__ == "__main__":
    main()