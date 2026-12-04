import json
import os
import jax.numpy as jnp
from JaxPref.jax_utils import batch_to_jax
from JaxPref.chess_convert import *
import pickle

_REWARD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reward')
_STATS_PATH = os.path.join(_REWARD_DIR, 'reward_stats.json')

def load_reward_stats(mode: str):
    """reward_stats.json에서 모드별 mean/std 로드. mode: 'begin'|'inter'|'exp'"""
    with open(_STATS_PATH, 'r') as f:
        stats = json.load(f)
    entry = stats[mode]
    # dataA/dataB로 나뉜 구조인 경우 합산하여 단일 mean/std 계산
    if 'mean' not in entry:
        splits = list(entry.values())
        combined_mean = np.mean([s['mean'] for s in splits])
        combined_std  = np.sqrt(np.mean([s['std']**2 + (s['mean'] - combined_mean)**2
                                         for s in splits]))
        return combined_mean, combined_std
    return entry['mean'], entry['std']

def flip_uci(uci: str) -> str:

    def flip_square(sq):
        file = sq[0]
        rank = sq[1]
        flipped_file = chr(ord('h') - (ord(file) - ord('a')))
        flipped_rank = str(9 - int(rank))
        return flipped_file + flipped_rank

    from_sq, to_sq = uci[:2], uci[2:4]
    flipped = flip_square(from_sq) + flip_square(to_sq)
    if len(uci) > 4:
        flipped += uci[4]
    return flipped

def mirror_square(sq):
    file = sq[0]                # a~h 그대로
    rank = int(sq[1])           # 1~8
    mirrored_rank = 9 - rank    # 1↔8, 2↔7, …
    return f"{file}{mirrored_rank}"

def mirror_uci(uci):
    start = uci[:2]
    end = uci[2:4]
    promo = uci[4:] if len(uci) > 4 else ""
    return mirror_square(start) + mirror_square(end) + promo


def uci_move_to_index(move):
    from_square = move.from_square
    to_square = move.to_square
    move_index = 64 * from_square + to_square
    return move_index

def encode_action(action, num_classes=4672):
    action = action - 1
    one_hot_action = np.eye(num_classes)[action]
    return one_hot_action

def get_rewards_from_moves(moves, reward_model, len_query=4, r_mean=0.0, r_std=1.0):

    board = chess.Board()
    states, obs_list, action_list = [], [], []

    for t, move_str in enumerate(moves):
        is_black_move = (t % 2 == 1)
        if is_black_move:
           move_str = mirror_uci(move_str)
        move = chess.Move.from_uci(move_str)
        states.append(get_board_features(board))
        obs = get_lc0_input_planes(
            stack_observations(states[: t + 1], history_size=8)
        )
        obs_list.append(obs)
        action_list.append(uci_move_to_index(move))
        board.push(move)

    obs_array = np.array(obs_list)
    act_array = np.array(action_list)
    rewards = []

    for i in range(len(moves)):
        start_idx = max(0, i - len_query + 1)
        end_idx = i + 1

        obs_seq = obs_array[start_idx:end_idx]
        act_seq = act_array[start_idx:end_idx]
        original_length = len(obs_seq)
        timesteps = np.arange(original_length)

        if original_length > len_query:
            obs_seq = obs_seq[-len_query:]
            act_seq = act_seq[-len_query:]
            timesteps = timesteps[-len_query:]
            attn_mask = np.ones((len_query,), dtype=np.float32)
        elif original_length < len_query:
            pad_len = len_query - original_length
            obs_seq = np.pad(obs_seq, ((pad_len, 0), (0, 0), (0, 0), (0, 0)), mode="constant")
            act_seq = np.pad(act_seq, (pad_len, 0), mode="constant")
            timesteps = np.pad(timesteps, (pad_len, 0), mode="constant")
            attn_mask = np.concatenate([
                np.zeros((pad_len,), dtype=np.float32),
                np.ones((original_length,), dtype=np.float32),
            ])
        else:
            attn_mask = np.ones((len_query,), dtype=np.float32)

        jax_input = batch_to_jax({
            "observations": obs_seq.reshape(1, len_query, 8, 8, 112),
            "actions": encode_action(act_seq[None, :], 4672),
            "timestep": timesteps[None, :],
            "attn_mask": attn_mask[None, :]
        })

        new_reward, _ = reward_model.get_reward(jax_input)
        new_reward = new_reward.reshape(1, len_query) * jax_input["attn_mask"]
        new_reward = jnp.sum(new_reward, axis=1) / jnp.sum(jax_input["attn_mask"], axis=1)
        reward_value = float(new_reward.squeeze())
        rewards.append(reward_value)

    rewards = jnp.array(rewards)
    rewards_norm = (rewards - r_mean) / (r_std + 1e-8)
    rewards_norm = jnp.tanh(rewards_norm)

    return rewards_norm, np.array(rewards)  # (normalized, raw)

def plot_rewards(moves, rewards_norm, rewards_raw, mode='', save_path=None):
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from scipy.stats import gaussian_kde

    rewards_norm = np.array(rewards_norm)
    rewards_raw  = np.array(rewards_raw)
    n = len(moves)
    xs = np.arange(1, n + 1)

    white_idx = np.array([i for i in range(n) if i % 2 == 0])
    black_idx = np.array([i for i in range(n) if i % 2 == 1])

    fig = plt.figure(figsize=(max(14, n * 0.3) + 4, 8))
    gs  = gridspec.GridSpec(2, 2, width_ratios=[5, 1], hspace=0.35, wspace=0.08)
    fig.suptitle(f'Reward per Move  [{mode}]', fontsize=13, fontweight='bold')

    for row, (rewards, title) in enumerate([(rewards_raw,  'Raw Reward'),
                                             (rewards_norm, 'Normalized Reward')]):
        ax_ts  = fig.add_subplot(gs[row, 0])
        ax_kde = fig.add_subplot(gs[row, 1], sharey=ax_ts)

        # --- 시계열 ---
        ax_ts.plot(xs, rewards, color='gray', lw=1, zorder=1)
        # ax_ts.scatter(xs[white_idx], rewards[white_idx], color='steelblue',
        #               s=40, zorder=2, label='White')
        # ax_ts.scatter(xs[black_idx], rewards[black_idx], color='tomato',
        #               s=40, zorder=2, label='Black')
        ax_ts.scatter(xs, rewards, color='steelblue', s=30, zorder=2)
        ax_ts.axhline(0, color='black', lw=0.8, linestyle='--', alpha=0.4)
        stat_txt = f"mean={rewards.mean():.3f}  std={rewards.std():.3f}  min={rewards.min():.3f}  max={rewards.max():.3f}"
        ax_ts.set_ylabel(f"{title}\n{stat_txt}", fontsize=8)
        # ax_ts.legend(fontsize=8, loc='upper right')
        ax_ts.grid(alpha=0.3)
        if row == 1:
            ax_ts.set_xlabel('Move number')

        step = max(1, n // 20)
        for i in range(0, n, step):
            ax_ts.annotate(moves[i], xy=(xs[i], rewards[i]),
                           fontsize=6, ha='center', va='bottom',
                           xytext=(0, 4), textcoords='offset points', color='dimgray')

        # --- KDE ---
        ys = np.linspace(rewards.min(), rewards.max(), 300)
        kde = gaussian_kde(rewards, bw_method='scott')
        ax_kde.fill_betweenx(ys, kde(ys), alpha=0.3, color='steelblue')
        ax_kde.plot(kde(ys), ys, color='steelblue', lw=1.5)
        ax_kde.axhline(0, color='black', lw=0.8, linestyle='--', alpha=0.4)
        ax_kde.axhline(rewards.mean(), color='tomato', lw=1, linestyle=':', alpha=0.8)
        ax_kde.set_xlabel('Density', fontsize=8)
        ax_kde.tick_params(labelleft=False)
        ax_kde.grid(alpha=0.3)

    if save_path is None:
        save_path = os.path.join(_REWARD_DIR, f'reward_plot_{mode}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[plot] saved → {save_path}")
    plt.close()


if __name__ == "__main__":
    # uci_moves = [
    #     "g1f3", "c2c3", "d2d4", "g1f3", "e2e3", "d2d4", "h2h3", "d1c2", "b2b3", "c1f4",
    #     "f1d3", "f4d6", "c2d3", "c2e4", "f3e5", "b1a3", "d1c2", "e2e3", "h3h4", "f3g1",
    #     "e1e2", "h2h3", "b3b4", "a1b1", "c2a4", "f1d3", "e2f1", "a3c2", "a4d1", "g1e2",
    #     "d1h5", "c2a3", "h5f7", "e1d1", "f7e6", "d1e1", "e6d6", "b1c1", "h1h3", "a3c4",
    #     "d4c5", "b2b3", "g2g4", "h1h2", "f1e2", "c1a1", "b1a3", "b3c4", "d6e6", "h3h4",
    #     "h3f3", "a1d1", "f3f8", "e1f1", "e6f7"
    # ]
    uci_moves = ['e2e4', 'e2e4', 'g1f3', 'g1f3', 'd2d4', 'f3e5', 'f1d3', 'd2d4', 'f3e5', 'b1d2', 'e1e2', 'd2e4', 'd4e5', 'f1c4', 'd3e4', 'd1h5', 'e4f3', 'h5f7', 'e2d3', 'c1f4', 'd3c3', 'd4d5', 'c3b3', 'f4e3', 'c2c4', 'd5c6', 'b3c3', 'a1d1', 'd1a4', 'c2c3', 'h1d1', 'e1h1', 'a4f4', 'b2b4', 'd1d2', 'b4b5', 'c3c2', 'd1d7', 'b1d2', 'f1d1', 'c2b1', 'd1d5', 'd2e4', 'f7f8', 'b2b3', 'f8d6', 'b1b2', 'd5e5', 'f4e4', 'c4d5', 'e4d4', 'd6d5', 'b2c2', 'e3f4', 'f3e4', 'f4e5']

    MODELS = {
        'begin': '/home/hail/chess_pt/JaxPref/reward_model/chess/PrefTransformer/beginner_0407/s5/best_model.pkl',
        'inter': '/home/hail/chess_pt/JaxPref/reward_model/chess/PrefTransformer/intermediate_0407/s5/best_model.pkl',
        'exp':   '/home/hail/chess_pt/JaxPref/reward_model/chess/PrefTransformer/expert_0407/s5/best_model.pkl',
    }
    # COLORS = {'begin': '#4C72B0', 'inter': '#DD8452', 'exp': '#55A868'}
    # LABELS = {'begin': 'Beginner', 'inter': 'Intermediate', 'exp': 'Expert'}

    # import matplotlib.pyplot as plt
    # from scipy.stats import gaussian_kde

    # all_norm, all_raw = {}, {}
    # for mode, model_path in MODELS.items():
    #     print(f"[{mode}] computing rewards...")
    #     with open(model_path, 'rb') as f:
    #         rm = pickle.load(f)['reward_model']
    #     r_mean, r_std = load_reward_stats(mode)
    #     r_norm, r_raw = get_rewards_from_moves(uci_moves, rm, len_query=4,
    #                                             r_mean=r_mean, r_std=r_std)
    #     all_norm[mode] = np.array(r_norm)
    #     all_raw[mode]  = np.array(r_raw)

    # xs = np.arange(1, len(uci_moves) + 1)
    # fig, axes = plt.subplots(2, 2, figsize=(16, 8),
    #                           gridspec_kw={'width_ratios': [5, 1], 'wspace': 0.08, 'hspace': 0.35})
    # fig.suptitle('Reward Distribution — begin / inter / exp', fontsize=13, fontweight='bold')

    # for row, (rewards_dict, title) in enumerate([(all_raw, 'Raw Reward'),
    #                                               (all_norm, 'Normalized Reward')]):
    #     ax_ts  = axes[row, 0]
    #     ax_kde = axes[row, 1]

    #     for mode, rewards in rewards_dict.items():
    #         ax_ts.plot(xs, rewards, color=COLORS[mode], lw=1.5, label=LABELS[mode])
    #         ys  = np.linspace(rewards.min(), rewards.max(), 300)
    #         kde = gaussian_kde(rewards, bw_method='scott')
    #         ax_kde.fill_betweenx(ys, kde(ys), alpha=0.2, color=COLORS[mode])
    #         ax_kde.plot(kde(ys), ys, color=COLORS[mode], lw=1.5, label=LABELS[mode])

    #     ax_ts.axhline(0, color='black', lw=0.8, linestyle='--', alpha=0.4)
    #     ax_ts.set_ylabel(title, fontsize=9)
    #     ax_ts.legend(fontsize=8, loc='upper right')
    #     ax_ts.grid(alpha=0.3)
    #     ax_kde.axhline(0, color='black', lw=0.8, linestyle='--', alpha=0.4)
    #     ax_kde.tick_params(labelleft=False)
    #     ax_kde.set_xlabel('Density', fontsize=8)
    #     ax_kde.grid(alpha=0.3)
    #     if row == 1:
    #         ax_ts.set_xlabel('Move number')

    # save_path = os.path.join(_REWARD_DIR, 'reward_plot_all_modes.png')
    # plt.savefig(save_path, dpi=150, bbox_inches='tight')
    # print(f"[plot] saved → {save_path}")
