from __future__ import annotations

import random
from pathlib import Path

# ---------------------------------------------------------------------------
# One-off maintenance script: inter_policy_table currently keeps one CSV per
# game (~94k games) for every network. That's far more than any analysis
# needs, so this trims each network folder down to KEEP_N games, using the
# same randomly sampled game_id set for all networks (so cross-network
# comparisons stay apples-to-apples). inter_mid (BEGIN_TOP) is never touched.
# ---------------------------------------------------------------------------

BEGIN_TOP = Path("/home/hail/HDD/inter_mid")
POLICY_TABLE_ROOT = Path("/home/hail/HDD/inter_policy_table")
KEEP_N = 20_000
SEED = 42
KEEP_LIST_PATH = POLICY_TABLE_ROOT / "_kept_game_ids.txt"


def csv_stems(directory: Path) -> set[str]:
    return {path.stem for path in directory.iterdir() if path.suffix.lower() == ".csv"}


def main() -> None:
    network_dirs = sorted(d for d in POLICY_TABLE_ROOT.iterdir() if d.is_dir())
    if not network_dirs:
        raise RuntimeError(f"No network subdirectories found under {POLICY_TABLE_ROOT}")

    common = csv_stems(BEGIN_TOP)
    for d in network_dirs:
        common &= csv_stems(d)
    common_sorted = sorted(common)
    print(f"[common] games shared by inter_mid and all {len(network_dirs)} networks: {len(common_sorted):,}")

    if len(common_sorted) <= KEEP_N:
        raise RuntimeError(
            f"Only {len(common_sorted):,} common games available, nothing to trim to {KEEP_N:,}."
        )

    keep = set(random.Random(SEED).sample(common_sorted, KEEP_N))
    KEEP_LIST_PATH.write_text("\n".join(sorted(keep)) + "\n")
    print(f"[keep] sampled {len(keep):,} game_ids (seed={SEED}); list saved -> {KEEP_LIST_PATH}")

    for d in network_dirs:
        to_delete = [p for p in d.glob("*.csv") if p.stem not in keep]
        for p in to_delete:
            p.unlink()
        remaining = sum(1 for _ in d.glob("*.csv"))
        print(f"[trim] {d.name}: deleted {len(to_delete):,}, remaining {remaining:,}")


if __name__ == "__main__":
    main()
