# LcH eval NLL on the reward model's training datasets
import os
import sys
import math
import queue
import threading
import subprocess
import numpy as np
import pandas as pd
import chess

sys.path.insert(0, "/home/hail/pt_lc0_inter")

LC0_PATH  = "/home/hail/pt_lc0_inter/lc0/build/lc0"
NODES     = 10         
BACKEND   = "cuda"


WEIGHTS_DIR = "/home/hail/HDD/total_q=1_1e-4/"
EVAL_SETS = [
    {
        "dir_a":   "/home/hail/HDD/begin_vs_merged_3/dataA",
        "dir_b":   "/home/hail/HDD/begin_vs_merged_3/dataB",
        "out_csv": "/home/hail/chess_pt/nll/run3/nll_results_inter_q=1_total_begin.csv",
    },
    {
        "dir_a":   "/home/hail/HDD/exp_vs_merged_3/dataA",
        "dir_b":   "/home/hail/HDD/exp_vs_merged_3/dataB",
        "out_csv": "/home/hail/chess_pt/nll/run3/nll_results_inter_q=1_total_exp.csv",
    },
    {
        "dir_a":   "/home/hail/HDD/inter_vs_merged_3/dataA",
        "dir_b":   "/home/hail/HDD/inter_vs_merged_3/dataB",
        "out_csv": "/home/hail/chess_pt/nll/run3/nll_results_inter_q=1_total_inter.csv",
    },
]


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

def _query_policy(proc, q, board, nodes=NODES):
    proc.stdin.write(f"position fen {board.fen()}\n")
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
            visits = None
            if "N:" in parts:
                n_idx = parts.index("N:") + 1
                if parts[n_idx].isdigit():
                    visits = int(parts[n_idx])
            for token in parts:
                if "N:" in token and token != "N:":
                    val = token.split("N:")[-1].strip(")")
                    if val.isdigit():
                        visits = int(val)
            if visits is not None:
                move_visits[move] = visits
        except Exception:
            continue
    total = sum(move_visits.values())
    if total == 0:
        return {}
    return {move: v / total for move, v in move_visits.items()}

# ── data helpers ──────────────────────────────────────────────────────────────

def load_trajectories(data_dir):
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))
    rows = []
    for f in files:
        df = pd.read_csv(os.path.join(data_dir, f))
        rows.append(df.iloc[0]["trajectory"])
    return rows


def get_unique_positions(trajs_list):
    """여러 eval set의 trajectory를 합쳐 unique FEN 위치를 한 번만 추출."""
    seen = {}
    for trajs in trajs_list:
        for traj in trajs:
            moves = traj.strip().split()
            board = chess.Board()
            for move in moves:
                fen = board.fen()
                if fen not in seen:
                    seen[fen] = board.copy()
                try:
                    board.push_uci(move)
                except Exception:
                    break
    return list(seen.items())  # [(fen, board_copy), ...]


def build_cache(positions, proc, q):
    """pre-computed position 리스트로 policy cache 구축."""
    cache = {}
    total = len(positions)
    for i, (fen, board_copy) in enumerate(positions):
        cache[fen] = _query_policy(proc, q, board_copy)
        if (i + 1) % 1000 == 0:
            print(f"    [cache {i+1}/{total}]", flush=True)
    return cache


def traj_log_prob(cache, trajectory_str):
    moves = trajectory_str.strip().split()
    board = chess.Board()
    total_ll = 0.0
    for move in moves:
        policy = cache.get(board.fen(), {})
        lc0_p = max(policy.get(move, 0.0), 1e-9)
        total_ll += math.log(lc0_p)
        try:
            board.push_uci(move)
        except Exception:
            break
    return total_ll

# ── core ──────────────────────────────────────────────────────────────────────

def parse_step(filename):
    import re
    m = re.search(r"-(\d+)\.pb\.gz$", filename)
    return int(m.group(1)) if m else -1


def compute_nll_for_eval_sets(weights_path, positions, eval_sets):
    """하나의 weight로 lc0를 한 번만 켜고, 모든 eval_set에 대해 NLL 계산."""
    print(f"  Starting lc0: {os.path.basename(weights_path)}")
    proc, q = _open_lc0(weights_path)

    print(f"  Building cache ({len(positions)} positions) ...", flush=True)
    cache = build_cache(positions, proc, q)

    proc.kill()
    proc.wait()

    results = []
    for es in eval_sets:
        trajs_a, trajs_b = es["trajs_a"], es["trajs_b"]
        n = min(len(trajs_a), len(trajs_b))
        ta, tb = trajs_a[:n], trajs_b[:n]

        scores_a = [traj_log_prob(cache, t) for t in ta]
        scores_b = [traj_log_prob(cache, t) for t in tb]

        sa = np.array(scores_a)
        sb = np.array(scores_b)
        log_p_A = sa - np.logaddexp(sa, sb)
        nll_sum = float(-np.sum(log_p_A))

        results.append({"nll_sum": nll_sum, "n": n})

    return results


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("eval_nll_lc0.py  (step-by-step per network, multi eval_dir)")
    print(f"  nodes : {NODES}")
    print(f"  eval sets : {len(EVAL_SETS)}")
    print("=" * 60)

    # eval set별 trajectory 로드
    for es in EVAL_SETS:
        print(f"Loading trajectories ... {es['dir_a']}")
        es["trajs_a"] = load_trajectories(es["dir_a"])
        es["trajs_b"] = load_trajectories(es["dir_b"])
        print(f"  dataA: {len(es['trajs_a'])}  dataB: {len(es['trajs_b'])}")

    print("Pre-computing unique positions (전체 eval set 합산) ...")
    unique_positions = get_unique_positions([es["trajs_a"] + es["trajs_b"] for es in EVAL_SETS])
    print(f"  {len(unique_positions)} unique positions")

    # eval set별 resume 상태 로드
    for es in EVAL_SETS:
        es["all_records"] = []
        es["completed"] = set()
        if os.path.exists(es["out_csv"]):
            existing_df = pd.read_csv(es["out_csv"])
            es["all_records"] = existing_df.to_dict("records")
            es["completed"] = {(r["network"], r["step"]) for r in es["all_records"]}
            print(f"Resume [{os.path.basename(es['out_csv'])}]: {len(es['completed'])} steps done, skipping ...")

    SKIP_NETS = {"768x15"}

    net_dirs = sorted(
        d for d in os.listdir(WEIGHTS_DIR)
        if os.path.isdir(os.path.join(WEIGHTS_DIR, d))
        and not any(d.startswith(s) for s in SKIP_NETS)
    )

    for net_name in net_dirs:
        net_dir = os.path.join(WEIGHTS_DIR, net_name)

        pb_files = sorted(
            [f for f in os.listdir(net_dir) if f.endswith(".pb.gz")],
            key=parse_step
        )

        if not pb_files:
            print(f"\n[{net_name}] pb.gz 없음, skip")
            continue

        print(f"\n{'='*60}")
        print(f"[{net_name}]  {len(pb_files)} steps")

        for pf in pb_files:
            step = parse_step(pf)

            # 모든 eval set이 이미 완료된 step이면 스킵
            if all((net_name, step) in es["completed"] for es in EVAL_SETS):
                print(f"  step {step:>4} ... skip (all done)")
                continue

            wpath = os.path.join(net_dir, pf)
            print(f"  step {step:>4} ...", end=" ", flush=True)
            results = compute_nll_for_eval_sets(wpath, unique_positions, EVAL_SETS)

            for es, r in zip(EVAL_SETS, results):
                if (net_name, step) in es["completed"]:
                    continue
                es["all_records"].append({
                    "network": net_name,
                    "step":    step,
                    "nll_sum": r["nll_sum"],
                    "n":       r["n"],
                })
                pd.DataFrame(es["all_records"]).sort_values(["network", "step"]).reset_index(drop=True).to_csv(es["out_csv"], index=False)

            print(" ".join(f"NLL_sum[{i}]={r['nll_sum']:.4f}" for i, r in enumerate(results)))

    print("\n완료:")
    for es in EVAL_SETS:
        print(f"  → {es['out_csv']}")
