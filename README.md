# Solving Montezuma's Revenge with PPO + RND (+ optional NGU)

A faithful implementation of Proximal Policy Optimization with Random
Network Distillation curiosity for the canonical hard-exploration
benchmark, Montezuma's Revenge. Includes an optional Never-Give-Up
style episodic curiosity module.

**Empirical result on this repo** — full **5 M-step run**, NUM_ENVS = 4,
CPU, Tier 1 only, 5 h 19 min at stable ≈ 240 SPS:

- First key pickup (return = 100) at **169 k steps**
- Reach room 2 (return = 400) at **2.65 M steps**
- Best episodic return: **500** (step 2.68 M)
- **941 non-zero episodes** out of 27 576 total (lifetime)
- **86.4 % hit rate in the final 1 M steps**; **89.4 % peak** in the 4 M – 4.5 M bucket
- 276 episodes scored ≥ 400 (stable room-2 exploitation)

### Validation on the saved checkpoint

`test_model.py` loads `montezuma_agent.pth`, rolls out 20 k agent steps
(hard-capped at 20 episodes), writes an mp4 of the full rollout to
`videos/test_rollout.mp4`, and a JSON summary to `eval_results.json`:

```json
{
  "eval_steps": 20000,
  "episodes": 2,
  "mean_return": 100.0,
  "max_return": 100.0,
  "nonzero_episodes": 2,
  "hit_rate": 1.0,
  "return_counts": { "100": 2 },
  "video_path": "videos/test_rollout.mp4",
  "checkpoint": "montezuma_agent.pth"
}
```

Two episodes is a tiny sample — at eval time the agent survives ≈ 6.7 k
agent steps per episode, so 20 k steps only fits a handful of full
rollouts — but both returned 100 (key pickup), matching the training
exploitation regime. For a larger sample, bump `EVAL_STEPS` /
`MAX_EPISODES` at the top of `test_model.py`.

See [`RESEARCH_NOTES.md`](./RESEARCH_NOTES.md) for the full diagnosis,
citations, bucketed learning-curve table, and training-dynamics analysis,
and [`code_explanation.md`](./code_explanation.md) for a per-file tour
and a guide to reading every Tensorboard graph.

## Core concepts

- **Montezuma's Revenge**: a sparse-reward Atari game where no point is
  scored until the agent collects a key and opens a door. Random
  exploration cannot solve it — it is the textbook test of intrinsic
  motivation in deep RL.
- **Proximal Policy Optimization (PPO)** (Schulman et al. 2017): the
  policy optimiser. This repo uses a **dual value head** variant
  (extrinsic γ = 0.999 + intrinsic γ = 0.99), following
  [Burda et al. 2018 §3](https://arxiv.org/abs/1810.12894).
- **Random Network Distillation (RND)**: a fixed random projection +
  trainable predictor. Prediction error = curiosity reward.
- **NGU-style episodic curiosity** (optional,
  [Badia et al. 2020](https://arxiv.org/abs/2002.06038)): per-episode
  k-NN pseudo-count on the frozen RND-target embedding. Combined with
  the lifelong RND bonus via NGU Eq. (1).

## How to run

### 1. Set up the environment

```bash
python -m venv venv
source venv/bin/activate       # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure the run

All hyperparameters are in [`config.py`](./config.py). Every non-obvious
default has an inline citation. For a first sanity run, the values in
`RESEARCH_NOTES.md` §4 are a good starting point:

```python
TOTAL_TIMESTEPS = 2_000_000    # enough to see first-room scores
NUM_ENVS = 8                   # raise as far as your CPU tolerates
USE_EPISODIC_CURIOSITY = False # flip to True after Tier-1 baseline works
```

### 3. Train

```bash
python train.py
tensorboard --logdir logs
```

Key scalars to pin in the TensorBoard UI (smoothing ~0.6):

| Scalar | What healthy looks like |
|---|---|
| `charts/episodic_return` | Flat at 0 for many updates, then jumps to 100+ |
| `charts/episodic_length` | Monotonically growing — agent surviving longer |
| `rewards/int_reward_rms_var` | Small but **non-zero** throughout (old bug: flat at 0) |
| `rewards/intrinsic_mean_norm` | 0.005–0.1 range, drifts down as RND learns the distribution |
| `exploration/episodic_reward_mean` | Non-zero only when `USE_EPISODIC_CURIOSITY=True`; falls as same-episode states repeat |
| `exploration/lifelong_multiplier_mean` | NGU lifelong multiplier from RND, clipped by `EPISODIC_RND_CAP` |
| `losses/rnd_loss` | Downward trend, never hits 0 |
| `losses/value_loss_ext` / `losses/value_loss_int` | Two separate lines; ext spikes when reward first discovered |
| `losses/entropy` | Starts at `ln 18 ≈ 2.89`; stays > 1.0 for at least a few M steps |
| `charts/SPS` | Stable; watch for thermal-throttling decay on long CPU runs |

See [`code_explanation.md`](./code_explanation.md) for a full glossary.

### 4. Evaluate

The final checkpoint is saved to `montezuma_agent.pth`. Load and roll
it out via:

```bash
python test_model.py
```

## Files

| File | Role |
|---|---|
| `config.py` | Hyperparameters with paper citations |
| `env_wrapper.py` | Atari preprocessing (NoOp, MaxSkip, WarpFrame, FrameStack) |
| `ppo_agent.py` | Dual-value-head actor-critic |
| `rnd.py` | Single-frame RND target + predictor |
| `running_stats.py` | `RunningMeanStd` + `RewardForwardFilter` (openai/RND port) |
| `episodic_memory.py` | Optional NGU-style k-NN episodic novelty |
| `train.py` | Main loop: dual-stream rollout + GAE + PPO update |
| `test_model.py` | Load + roll out a saved checkpoint |
| `visualize.py` | Plot `charts/episodic_return` from the latest log |
| `RESEARCH_NOTES.md` | Diagnosis + empirical results + literature references |
| `code_explanation.md` | Per-file tour + Tensorboard graph glossary |

## Key references

- Burda, Edwards, Storkey, Klimov. *Exploration by Random Network
  Distillation.* ICLR 2019.
  [arXiv:1810.12894](https://arxiv.org/abs/1810.12894) ·
  [reference code](https://github.com/openai/random-network-distillation).
- Badia, Sprechmann, Vitvitskyi, et al. *Never Give Up: Learning
  Directed Exploration Strategies.* ICLR 2020.
  [arXiv:2002.06038](https://arxiv.org/abs/2002.06038).
- Schulman, Wolski, Dhariwal, Radford, Klimov. *Proximal Policy
  Optimization.* 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).
- CleanRL reference reproduction:
  [`ppo_rnd_envpool.py`](https://docs.cleanrl.dev/rl-algorithms/ppo-rnd/).
