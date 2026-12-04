

import os
import pickle
import numpy as np
import jax.numpy as jnp

from JaxPref.jax_utils import batch_to_jax
from JaxPref.chess_convert import *

_REWARD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reward')

CAL_PATHS = {
    'begin': '/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer/beginner_0407/s5/final_cal.pkl',
    'inter': '/home/hail/chess_pt/JaxPref/reward_model/chess/PrefTransformer/intermediate_0407/s5/final_cal.pkl',
    'exp':   '/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer/expert_0407/s5/final_cal.pkl',
}

MODEL_PATHS = {
    'begin': '/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer/beginner_0407/s5/best_model.pkl',
    'inter': '/home/hail/chess_pt/JaxPref/reward_model/chess/PrefTransformer/intermediate_0407/s5/best_model.pkl',
    'exp':   '/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer/expert_0407/s5/best_model.pkl',
}


def load_cal_params(mode: str):
    """final_cal.pkl에서 학습된 a, b 로드."""
    path = CAL_PATHS[mode]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[{mode}] final_cal.pkl 없음: {path}\n"
            f"  → postcal.py를 먼저 실행하세요."
        )
    with open(path, 'rb') as f:
        ckpt = pickle.load(f)
    a = float(ckpt['cal_params']['a'])
    b = float(ckpt['cal_params']['b'])
    return a, b


def mirror_square(sq):
    file = sq[0]
    rank = int(sq[1])
    return f"{file}{9 - rank}"

def mirror_uci(uci):
    start, end = uci[:2], uci[2:4]
    promo = uci[4:] if len(uci) > 4 else ""
    return mirror_square(start) + mirror_square(end) + promo

def uci_move_to_index(move):
    return 64 * move.from_square + move.to_square

def encode_action(action, num_classes=4672):
    action = action - 1
    return jnp.eye(num_classes)[action]


def get_rewards_postcal(moves, reward_model, cal_a, cal_b, len_query=4):
    """
    postcal 파라미터로 보정된 reward 반환.
    returns: (calibrated_rewards, raw_rewards)
    """
    board = chess.Board()
    states, obs_list, action_list = [], [], []

    for t, move_str in enumerate(moves):
        if t % 2 == 1:
            move_str = mirror_uci(move_str)
        move = chess.Move.from_uci(move_str)
        states.append(get_board_features(board))
        obs = get_lc0_input_planes(
            stack_observations(states[:t + 1], history_size=8)
        )
        obs_list.append(obs)
        action_list.append(uci_move_to_index(move))
        board.push(move)

    obs_array = jnp.array(obs_list)
    act_array = jnp.array(action_list)
    rewards = []

    for i in range(len(moves)):
        start_idx = max(0, i - len_query + 1)
        obs_seq = obs_array[start_idx:i + 1]
        act_seq = act_array[start_idx:i + 1]
        orig = len(obs_seq)
        timesteps = jnp.arange(orig)

        if orig < len_query:
            pad = len_query - orig
            obs_seq   = jnp.pad(obs_seq, ((pad, 0), (0,0),(0,0),(0,0)), mode='constant')
            act_seq   = jnp.pad(act_seq, (pad, 0), mode='constant')
            timesteps = jnp.pad(timesteps, (pad, 0), mode='constant')
            attn_mask = jnp.concatenate([jnp.zeros(pad), jnp.ones(orig)]).astype(jnp.float32)
        else:
            attn_mask = jnp.ones(len_query, dtype=jnp.float32)

        jax_input = batch_to_jax({
            "observations": obs_seq.reshape(1, len_query, 8, 8, 112),
            "actions":      encode_action(act_seq[None, :], 4672),
            "timestep":     timesteps[None, :],
            "attn_mask":    attn_mask[None, :],
        })

        r, _ = reward_model.get_reward(jax_input)
        r = r.reshape(1, len_query) * jax_input["attn_mask"]
        r = jnp.sum(r, axis=1) / jnp.sum(jax_input["attn_mask"], axis=1)
        rewards.append(float(r.squeeze()))

    rewards_raw = jnp.array(rewards)
    rewards_cal = jnp.tanh(cal_a * (rewards_raw - cal_b))   # postcal 적용
    return rewards_cal, rewards_raw


def plot_postcal(moves, results: dict, save_path=None):
    """
    results: {'begin': (cal, raw), 'inter': (cal, raw), 'exp': (cal, raw)}
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from scipy.stats import gaussian_kde

    COLORS = {'begin': '#4C72B0', 'inter': '#DD8452', 'exp': '#55A868'}
    LABELS = {'begin': 'Beginner', 'inter': 'Intermediate', 'exp': 'Expert'}

    n  = len(moves)
    xs = np.arange(1, n + 1)

    fig = plt.figure(figsize=(max(14, n * 0.3) + 4, 8))
    gs  = gridspec.GridSpec(2, 2, width_ratios=[5, 1], hspace=0.35, wspace=0.08)
    fig.suptitle('Postcal Reward — begin / inter / exp', fontsize=13, fontweight='bold')

    for row, key, title in [(0, 'raw', 'Raw Reward'),
                             (1, 'cal', 'Calibrated Reward  a*(r-b)')]:
        ax_ts  = fig.add_subplot(gs[row, 0])
        ax_kde = fig.add_subplot(gs[row, 1], sharey=ax_ts)

        for mode, (r_cal, r_raw) in results.items():
            r = r_raw if key == 'raw' else r_cal
            ax_ts.plot(xs, r, color=COLORS[mode], lw=1.5, label=LABELS[mode])
            ys  = np.linspace(r.min(), r.max(), 300)
            kde = gaussian_kde(r, bw_method='scott')
            ax_kde.fill_betweenx(ys, kde(ys), alpha=0.2, color=COLORS[mode])
            ax_kde.plot(kde(ys), ys, color=COLORS[mode], lw=1.5)

        ax_ts.axhline(0, color='black', lw=0.8, linestyle='--', alpha=0.4)
        ax_ts.set_ylabel(title, fontsize=9)
        ax_ts.legend(fontsize=8, loc='upper right')
        ax_ts.grid(alpha=0.3)
        ax_kde.axhline(0, color='black', lw=0.8, linestyle='--', alpha=0.4)
        ax_kde.tick_params(labelleft=False)
        ax_kde.set_xlabel('Density', fontsize=8)
        ax_kde.grid(alpha=0.3)
        if row == 1:
            ax_ts.set_xlabel('Move number')

    os.makedirs(_REWARD_DIR, exist_ok=True)
    if save_path is None:
        save_path = os.path.join(_REWARD_DIR, 'reward_plot_postcal.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[plot] saved → {save_path}")
    plt.close()


if __name__ == '__main__':
    uci_moves = ['e2e4', 'e2e4', 'g1f3', 'g1f3', 'd2d4', 'f3e5', 'f1d3', 'd2d4', 'f3e5',
                 'b1d2', 'e1e2', 'd2e4', 'd4e5', 'f1c4', 'd3e4', 'd1h5', 'e4f3', 'h5f7',
                 'e2d3', 'c1f4', 'd3c3', 'd4d5', 'c3b3', 'f4e3', 'c2c4', 'd5c6', 'b3c3',
                 'a1d1', 'd1a4', 'c2c3', 'h1d1', 'e1h1', 'a4f4', 'b2b4', 'd1d2', 'b4b5',
                 'c3c2', 'd1d7', 'b1d2', 'f1d1', 'c2b1', 'd1d5', 'd2e4', 'f7f8', 'b2b3',
                 'f8d6', 'b1b2', 'd5e5', 'f4e4', 'c4d5', 'e4d4', 'd6d5', 'b2c2', 'e3f4',
                 'f3e4', 'f4e5']

    results = {}
    for mode in ['begin', 'inter', 'exp']:
        print(f"\n[{mode}] loading...")
        with open(MODEL_PATHS[mode], 'rb') as f:
            rm = pickle.load(f)['reward_model']
        cal_a, cal_b = load_cal_params(mode)
        print(f"  a={cal_a:.4f}, b={cal_b:.4f}")
        r_cal, r_raw = get_rewards_postcal(uci_moves, rm, cal_a, cal_b, len_query=4)
        results[mode] = (r_cal, r_raw)

    plot_postcal(uci_moves, results)
