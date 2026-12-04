# Chess Preference Transformer: Learning a Human-Preference Reward Model for Chess

This repository trains a **reward model that reflects human move preferences in chess**, built on top of [Preference Transformer](https://openreview.net/forum?id=Peot1SFDX0) (Kim et al., ICLR 2023).

Instead of asking annotators to label preferences, we derive preference pairs directly from large-scale human game statistics: in a given position, a move that humans play **often** is treated as preferred over a move that humans play **rarely**. The reward model learns from these relative-frequency pairs which continuations humans tend to prefer.

<p align="center">
    <img src="fig_rm.png" width="900">
</p>

## Overview

- **Preference data from human games.** From a position reached in a human game, we look up how often human players chose each legal continuation (Lichess opening explorer statistics). A frequently chosen move (σ¹) and a rarely chosen move (σ⁰) from the same position form one preference pair, labeled σ¹ ≻ σ⁰.
- **Fixed sequence length of 4.** Each segment is a sequence of **4 (state, action) steps**, (s₁, a₁, …, s₄, a₄).
- **Pairs differ only at the last step.** The two segments of a pair share the same first steps, (s₁, a₁, …, s₃, a₃). They differ only in the **state and action of the last step**: {s₄⁰, a₄⁰} ≠ {s₄¹, a₄¹}. Any preference between σ¹ and σ⁰ therefore comes from that final step alone.
- **Preference Transformer reward.** Each segment is encoded by the Preference Transformer, which predicts per-step rewards r̂ₜ and importance weights wₜ. The weighted sums Σₜ wₜ r̂ₜ of the two segments are compared through a Bradley–Terry preference model P[σ¹ ≻ σ⁰].
- **Skill-level–specific models.** Pairs can be built per rating band, so a separate reward model can be trained for each skill level:

  | Group | Lichess ratings |
  |---|---|
  | `begin` | 400, 1000, 1200 |
  | `inter` | 1400, 1600, 1800 |
  | `expert` | 2000, 2200, 2500 |

## Based on Preference Transformer

This project builds on the official implementation of Preference Transformer:

```bibtex
@inproceedings{kim2023preference,
  title={Preference Transformer: Modeling Human Preferences using Transformers for {RL}},
  author={Changyeon Kim and Jongjin Park and Jinwoo Shin and Honglak Lee and Pieter Abbeel and Kimin Lee},
  booktitle={International Conference on Learning Representations},
  year={2023},
  url={https://openreview.net/forum?id=Peot1SFDX0}
}
```

## Acknowledgments

The code is based on [Preference Transformer](https://github.com/csmile-1006/PreferenceTransformer), which in turn builds on [Flaxmodels](https://github.com/matthias-wright/flaxmodels) and [IQL](https://github.com/ikostrikov/implicit_q_learning). Human move statistics come from the [Lichess opening explorer](https://lichess.org/analysis#explorer).

## License

This project is released under the [MIT License](LICENSE).
