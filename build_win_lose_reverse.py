# build win/lose/reverse CSVS for each LcH network
from __future__ import annotations

import csv
import shutil
from pathlib import Path


POLICY_TABLE_ROOT = Path("/home/hail/HDD/inter_policy_table")
TOP = Path("/home/hail/HDD/inter_mid")
WIN_ROOT = Path("/home/hail/HDD/inter_win")
LOSE_ROOT = Path("/home/hail/HDD/inter_lose")
REVERSE_ROOT = Path("/home/hail/HDD/inter_reverse")
KEPT_LIST = POLICY_TABLE_ROOT / "_kept_game_ids.txt"


def load_kept_stems() -> list[str]:
    return KEPT_LIST.read_text().split()


def white_outcome(stem: str) -> str | None:
    """'win'/'lose' for the White-playing agent, or None for a draw."""
    path = TOP / f"{stem}.csv"
    with path.open(newline="") as f:
        row = next(csv.DictReader(f))
    if row["no_winner"] == "True":
        return None
    if row["white_won"] == "True":
        return "win"
    if row["black_won"] == "True":
        return "lose"
    raise ValueError(f"Unexpected result columns in {path}: {row}")


def reverse_csv(src: Path, dst: Path) -> None:
    with src.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = header.index("move_ply")
        rows = list(reader)
    if not rows:
        return
    max_ply = max(int(r[idx]) for r in rows)
    for r in rows:
        r[idx] = str(int(r[idx]) - max_ply)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    stems = load_kept_stems()
    print(f"[load] {len(stems):,} kept game stems")

    outcome: dict[str, str | None] = {stem: white_outcome(stem) for stem in stems}
    n_win = sum(v == "win" for v in outcome.values())
    n_lose = sum(v == "lose" for v in outcome.values())
    n_draw = sum(v is None for v in outcome.values())
    print(f"[outcome] win={n_win:,} lose={n_lose:,} draw={n_draw:,}")

    network_dirs = sorted(d for d in POLICY_TABLE_ROOT.iterdir() if d.is_dir())
    for net_dir in network_dirs:
        win_dir = WIN_ROOT / net_dir.name
        lose_dir = LOSE_ROOT / net_dir.name
        rev_dir = REVERSE_ROOT / net_dir.name
        win_dir.mkdir(parents=True, exist_ok=True)
        lose_dir.mkdir(parents=True, exist_ok=True)
        rev_dir.mkdir(parents=True, exist_ok=True)

        copied_win = copied_lose = skipped_draw = 0
        for stem in stems:
            src = net_dir / f"{stem}.csv"
            result = outcome[stem]
            if result == "win":
                shutil.copy2(src, win_dir / src.name)
                copied_win += 1
            elif result == "lose":
                shutil.copy2(src, lose_dir / src.name)
                copied_lose += 1
            else:
                skipped_draw += 1
            reverse_csv(src, rev_dir / src.name)

        print(
            f"[{net_dir.name}] win={copied_win:,} lose={copied_lose:,} "
            f"draw_skipped={skipped_draw:,} reverse_total={len(stems):,}"
        )


if __name__ == "__main__":
    main()
