
import os
import pandas as pd

EXP_TOP  = "/home/hail/HDD/inter_mid"
PT_ROOT  = "/home/hail/HDD/inter_pt_policy"
LC0_ROOT = "/home/hail/HDD/inter_lc0_policy"
OUT_ROOT = "/home/hail/HDD/inter_policy_table"

PT_STEMS  = sorted(s for s in os.listdir(PT_ROOT)  if os.path.isdir(os.path.join(PT_ROOT,  s)))
LC0_STEMS = sorted(s for s in os.listdir(LC0_ROOT) if os.path.isdir(os.path.join(LC0_ROOT, s))
                   and s != "768x15x24h-t82-swa-7464000")

# PT weight ↔ LC0 weight 매칭
PAIRS = [
    ("48x5_20260722_lr1e-4.pb.gz",   "goodgyal-5"),
    ("192x16_20260801_lr1e-4.pb.gz", "goodgyal-6"),
    ("256x20_20260801_lr1e-4.pb.gz", "256x20-film-200000"),
    ("128x10_20260801_lr1e-4.pb.gz", "11258-128x10-se"),
]

game_files = sorted(f for f in os.listdir(EXP_TOP) if f.endswith(".csv"))

for pt_stem, _ in PAIRS:
    os.makedirs(os.path.join(OUT_ROOT, pt_stem), exist_ok=True)

print(f"pairs (PT → LC0):")
for pt_s, lc0_s in PAIRS:
    print(f"  {pt_s}  ←→  {lc0_s}")
print(f"games: {len(game_files)}  out: {OUT_ROOT}")
print("=" * 60)

for pt_stem, lc0_stem in PAIRS:
    print(f"\n[{pt_stem}]")
    for gi, gf in enumerate(game_files):
        out_path = os.path.join(OUT_ROOT, pt_stem, gf)
        if os.path.exists(out_path):
            continue

        base = pd.read_csv(os.path.join(EXP_TOP, gf),
                           usecols=["game_id", "move_ply", "move", "white_active"])
        base["white_active"] = base["white_active"].map({True: "white", False: "black"})
        df = base[["game_id", "move_ply", "move", "white_active"]].copy()

        lc0_prob = pd.read_csv(os.path.join(LC0_ROOT, lc0_stem, gf), usecols=["prob"])["prob"].values
        pt_prob  = pd.read_csv(os.path.join(PT_ROOT,  pt_stem,  gf), usecols=["prob"])["prob"].values

        df["prob(lc0)"] = lc0_prob
        df["prob(PT)"]  = pt_prob
        df["winner"] = (df["prob(PT)"] > df["prob(lc0)"]).map({True: "PT", False: "lc0"})

        df.to_csv(out_path, index=False)

        if gi % 2000 == 0:
            print(f"  [{gi}/{len(game_files)}] {gf}")

    print(f"  [{pt_stem}] done")

print("\n완료")
