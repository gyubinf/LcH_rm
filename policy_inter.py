
import os
import queue
import threading
import subprocess
import argparse
import atexit
from multiprocessing import Pool

import pandas as pd

LC0_PATH    = "/home/hail/pt_lc0_inter/lc0/build/lc0"
BACKEND     = "cuda"
NODES       = 10
IN_DIR      = "/home/hail/HDD/inter_mid"
WEIGHTS_DIR = None
OUT_ROOT    = "/home/hail/HDD/inter_pt_policy"
N_WORKERS   = 4

EXTRA_WEIGHTS = [
    "/home/hail/HDD/total_q=1_1e-4/48x5_20260722_lr1e-4.pb.gz",
    "/home/hail/HDD/total_q=1_1e-4/128x10_20260801_lr1e-4.pb.gz",
    "/home/hail/HDD/total_q=1_1e-4/192x16_20260801_lr1e-4.pb.gz",
    "/home/hail/HDD/total_q=1_1e-4/256x20_20260801_lr1e-4.pb.gz",
]

EXCLUDE_STEMS = [
    "768x15x24h-t82-swa-7464000",
]

# ── lc0 helpers ──────────────────────────────────────────────────────────────

def _reader(pipe, q):
    for line in pipe:
        q.put(line)

def _open_lc0(weights_path):
    proc = subprocess.Popen(
        [LC0_PATH, "classic", f"--weights={weights_path}",
         "--verbose-move-stats=true", f"--backend={BACKEND}"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    q = queue.Queue()
    threading.Thread(target=_reader, args=(proc.stdout, q), daemon=True).start()
    proc.stdin.write("uci\nisready\n")
    proc.stdin.flush()
    while True:
        line = q.get()
        if "readyok" in line:
            break
    return proc, q

def _query_policy(proc, q, fen, nodes=NODES):
    proc.stdin.write(f"position fen {fen}\n")
    proc.stdin.write(f"go nodes {nodes}\n")
    proc.stdin.flush()
    move_visits = {}
    while True:
        line = q.get()
        if "bestmove" in line:
            break
        if "string" not in line:
            continue
        parts = line.split()
        try:
            idx = parts.index("string") + 1
            move = parts[idx]
            if not (4 <= len(move) <= 5) or move[0] not in "abcdefgh" or move[2] not in "abcdefgh":
                continue
            if "N:" in parts:
                n_idx = parts.index("N:") + 1
                if parts[n_idx].isdigit():
                    move_visits[move] = int(parts[n_idx])
        except Exception:
            continue
    total = sum(move_visits.values())
    if total == 0:
        return {}
    return {m: v / total for m, v in move_visits.items()}


# ── parallel cache building ───────────────────────────────────────────────────

_g_proc = None
_g_q    = None

def _worker_init(weights_path):
    global _g_proc, _g_q
    _g_proc, _g_q = _open_lc0(weights_path)
    atexit.register(_worker_shutdown)

def _worker_shutdown():
    global _g_proc
    if _g_proc:
        try:
            _g_proc.kill()
            _g_proc.wait()
        except Exception:
            pass
        _g_proc = None

def _worker_query(fen):
    return fen, _query_policy(_g_proc, _g_q, fen)

def build_cache_parallel(weights_path, unique_fens, n_workers):
    total = len(unique_fens)
    cache = {}
    if n_workers <= 1:
        proc, q = _open_lc0(weights_path)
        for i, fen in enumerate(unique_fens):
            cache[fen] = _query_policy(proc, q, fen)
            if (i + 1) % 50000 == 0:
                print(f"    [cache {i+1}/{total}]", flush=True)
        proc.kill()
        proc.wait()
        return cache
    with Pool(n_workers, initializer=_worker_init, initargs=(weights_path,)) as pool:
        for i, (fen, policy) in enumerate(pool.imap_unordered(_worker_query, unique_fens, chunksize=64)):
            cache[fen] = policy
            if (i + 1) % 50000 == 0:
                print(f"    [cache {i+1}/{total}]", flush=True)
        pool.close()
        pool.join()
    return cache


# ── main logic ───────────────────────────────────────────────────────────────

def process_game(df, cache):
    records = []
    for _, row in df.iterrows():
        fen  = row["board"]
        move = row["move"]
        policy = cache.get(fen, {})
        prob = float(policy.get(move, 0.0))
        records.append({
            "game_id":  row["game_id"],
            "move_ply": int(row["move_ply"]),
            "move":     move,
            "prob":     prob,
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end",   type=int, default=None)
    args = parser.parse_args()

    weight_paths, weight_stems = [], []
    if WEIGHTS_DIR is not None:
        weight_files = sorted(f for f in os.listdir(WEIGHTS_DIR) if f.endswith(".pb.gz"))
        weight_paths = [os.path.join(WEIGHTS_DIR, f) for f in weight_files]
        weight_stems = [os.path.splitext(os.path.splitext(f)[0])[0] for f in weight_files]

    if EXCLUDE_STEMS:
        filtered = [(p, s) for p, s in zip(weight_paths, weight_stems) if s not in EXCLUDE_STEMS]
        weight_paths, weight_stems = (list(zip(*filtered)) if filtered else ([], []))

    for extra in EXTRA_WEIGHTS:
        stem = os.path.splitext(os.path.splitext(os.path.basename(extra))[0])[0]
        weight_paths.append(extra)
        weight_stems.append(stem)

    for stem in weight_stems:
        os.makedirs(os.path.join(OUT_ROOT, stem), exist_ok=True)

    game_files = sorted(f for f in os.listdir(IN_DIR) if f.endswith(".csv"))
    game_files = game_files[args.start:args.end]

    print(f"weights : {weight_stems}")
    print(f"games   : {len(game_files)}")
    print(f"out_root: {OUT_ROOT}")
    print("=" * 60)

    for wpath, stem in zip(weight_paths, weight_stems):
        out_dir = os.path.join(OUT_ROOT, stem)
        todo = [gf for gf in game_files
                if not os.path.exists(os.path.join(out_dir, gf))]

        if not todo:
            print(f"[{stem}] all done, skip")
            continue

        # pass 1: global unique FEN 수집
        print(f"[{stem}] {len(todo)}/{len(game_files)} games remaining")
        print(f"  collecting unique fens ...", flush=True)
        all_fens = set()
        game_dfs = {}
        for gf in todo:
            df = pd.read_csv(os.path.join(IN_DIR, gf))
            game_dfs[gf] = df
            all_fens.update(df["board"].unique())
        all_fens = list(all_fens)
        print(f"  unique fens: {len(all_fens)}", flush=True)

        # pass 2: 병렬 캐시 빌드
        n_workers = N_WORKERS
        print(f"  building cache (workers={n_workers}) ...", flush=True)
        cache = build_cache_parallel(wpath, all_fens, n_workers)
        print(f"  cache built", flush=True)

        # pass 3: 게임별 결과 저장
        for gi, gf in enumerate(todo):
            out_path = os.path.join(out_dir, gf)
            records = process_game(game_dfs[gf], cache)
            pd.DataFrame(records).to_csv(out_path, index=False)
            if gi % 500 == 0:
                print(f"  [{gi}/{len(todo)}] {gf}")

        print(f"[{stem}] done")

    print("\n완료")


if __name__ == "__main__":
    main()
