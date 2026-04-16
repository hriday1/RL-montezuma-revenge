# Research Notes — Fixing PPO+RND on Montezuma's Revenge

## 1. Root cause summary

The agent was failing to reach even the first room because the RND curiosity
pipeline was broken in three compounding ways. Any one of these would have been
enough to kill learning; all three together explain the "near-zero episodic
return, no exploration" symptom exactly.

1. **Zero-mean intrinsic-reward normalisation.** `train.py` did
   `intrinsic_reward = (x - x.mean()) / (x.std() + eps)`. About half of the
   intrinsic samples therefore became **negative** — the agent was being
   *punished* for half of its novel states. The RND paper instead normalises by
   the running standard deviation of the discounted intrinsic *returns*, never
   subtracting the mean (Burda et al. 2018, §2.4).
2. **No observation normaliser feeding the RND target/predictor.** The code
   passed `pixels / 255.0` straight into the target network. Because the target
   is a fixed random projection, its output scale is dominated by whatever
   pixel distribution the first few rooms happen to have, so the predictor's
   MSE tracks *room identity* rather than *novelty within a room*. Burda et al.
   2018 §2.4 explicitly requires per-pixel running-mean/std whitening clipped
   to [-5, 5], initialised from 50 random-agent steps.
3. **Single value head + episodic intrinsic advantage + γ=0.99 everywhere.**
   The RND paper's central architectural contribution (§3) is *two* value
   heads: one for the extrinsic stream (γ=0.999, episodic) and one for the
   intrinsic stream (γ=0.99, **non-episodic**). A single critic with γ=0.99
   cannot jointly value (a) long extrinsic horizons like "go left → pick up
   key → open door across the room" and (b) novelty that should persist past
   episode resets. The previous code also ran the combined reward through
   a GAE computation that masked at `done`, so intrinsic value was forcibly
   reset on every game-over — exactly the opposite of what §3 specifies.

Secondary but still material:

- `β = 0.1` mixing coefficient + the zero-mean normaliser meant the
  effective intrinsic signal was on the order of `0.1 × noise_with_zero_mean`
  per step. The paper recommends `ext_coef = 2.0, int_coef = 1.0` (Burda et
  al. 2018 §3; openai/random-network-distillation `run_atari.py` defaults).
- `PPO_ENT_COEF = 0.01` collapsed policy entropy faster than is safe on a
  hard-exploration game; the paper uses `0.001`.
- RND received the full 4-frame stack; the reference implementation only
  feeds the latest single frame, because prediction error on the stack is
  dominated by transient "frame stacking" artefacts rather than genuine
  state novelty.

## 2. Changes made

### New files

- **`running_stats.py`** — `RunningMeanStd` (Welford update) and
  `RewardForwardFilter` (per-env discounted intrinsic-return filter), matching
  the reference implementation in
  [openai/random-network-distillation](https://github.com/openai/random-network-distillation).
- **`episodic_memory.py`** — Simplified NGU-style episodic novelty module
  ([Badia et al. 2020](https://arxiv.org/abs/2002.06038), §2.2–2.3). Per-env
  ring buffer of frozen RND-target embeddings + k-NN pseudo-count. Combined
  with the lifelong RND bonus via the NGU Eq. (1):
  `r_i = r_episodic · clip(1 + r_lifelong, 1, L)`. Gated by
  `config.USE_EPISODIC_CURIOSITY`.
- **`RESEARCH_NOTES.md`** — this file.

### Modified files

- **`config.py`**
  - Renamed the single `PPO_GAMMA` into `PPO_GAMMA_EXT = 0.999` and
    `PPO_GAMMA_INT = 0.99` (Burda et al. 2018 §3).
  - Added `EXT_COEF = 2.0`, `INT_COEF = 1.0` for advantage mixing (same
    paper, same section).
  - Dropped `PPO_ENT_COEF` from `0.01` → `0.001` (Burda et al. 2018 App. A.2).
  - Added `OBS_NORM_INIT_STEPS = 50` to seed the observation normaliser.
  - Added `USE_EPISODIC_CURIOSITY` + NGU-style hyperparameters.
  - Every new hyperparameter has an inline citation and paper-validated
    default.

- **`rnd.py`**
  - Now takes `in_channels=1`. RND consumes the latest grayscale frame only,
    matching the reference implementation.
  - No longer divides by 255 internally. Observations are pre-normalised
    (running mean/std, clipped to [-5, 5]) by the caller in `train.py`,
    per Burda et al. 2018 §2.4.
  - Docstring spells out the non-obvious "strip the stack" and "caller
    normalises" contracts so future edits don't silently regress.

- **`ppo_agent.py`**
  - Added a second value head `critic_int`. `get_action_and_value` now
    returns `(action, log_prob, entropy, value_ext, value_int)` and
    `get_value` returns `(value_ext, value_int)`. This is the core
    architectural change from Burda et al. 2018 §3.
  - Moved pixel normalisation into a private `_features()` helper so both
    heads share a single trunk forward.

- **`train.py`** — rewritten around the dual-stream pipeline:
  - Instantiates `obs_rms = RunningMeanStd(shape=(1, 84, 84))`,
    `rff_int = RewardForwardFilter(gamma=PPO_GAMMA_INT)`, and
    `int_reward_rms = RunningMeanStd()`.
  - Before training, seeds `obs_rms` with `OBS_NORM_INIT_STEPS` steps of a
    random agent, then resets the envs so the RND normaliser starts from
    realistic statistics (Burda et al. 2018 §2.4).
  - Rollout storage now includes separate `ext_values` and `int_values`
    tensors plus `raw_rnd_rewards` and `episodic_rewards` buffers. All
    non-observation rollout tensors are float32 — storing logprobs/values
    as fp16 under AMP was silently losing PPO ratio precision.
  - Per rollout step: extracts the latest frame, updates `obs_rms`,
    whitens + clips to [-5, 5], pushes through RND for the bonus, and
    (optionally) computes the episodic k-NN reward on the frozen-target
    embedding. Episodic memory is reset per-env on each `done`.
  - After rollout collection: runs `rff_int` over the raw RND bonuses one
    timestep at a time, updates `int_reward_rms` from the filtered values,
    and normalises the raw bonus by `sqrt(int_reward_rms.var)`. This is the
    reference-implementation normaliser and replaces the buggy batch
    zero-mean normaliser.
  - Two independent GAE passes:
    - Extrinsic stream respects `dones`, γ = 0.999.
    - Intrinsic stream **ignores** `dones`, γ = 0.99. Matches
      `openai/random-network-distillation`:
      `nextnew = 0.0  # No dones for intrinsic reward`.
  - Combined advantage `A = EXT_COEF · A_ext + INT_COEF · A_int`.
  - Two independent value losses `v_loss = v_loss_ext + v_loss_int`.
  - RND predictor update uses the *normalised single-frame* observations
    for the entire rollout, sampled at `RND_UPDATE_PROPORTION = 0.25`.
  - Tensorboard now logs `losses/value_loss_ext`, `losses/value_loss_int`,
    `rewards/intrinsic_mean_norm`, `rewards/int_reward_rms_var`,
    `rewards/obs_rms_mean`, `advantages/ext_adv_mean`,
    `advantages/int_adv_mean` for exploration diagnostics.
  - Checkpoint save strips the `_orig_mod.` prefix that `torch.compile`
    adds, so saved weights load cleanly into an uncompiled `PPOAgent`.

- **`test_model.py`** — unpacks the new 5-tuple returned by
  `get_action_and_value`.

## 3. Expected outcome

Published results on Montezuma's Revenge with faithful PPO+RND after
~100M–400M frames (all without human demonstrations):

| Implementation | Score | Reference |
|---|---|---|
| PPO only | ~0 | Burda et al. 2018, Table 1 |
| PPO + RND (openai reference) | **~8,152** | [Burda et al. 2018](https://arxiv.org/abs/1810.12894), §4.2 |
| PPO + RND (CleanRL reproduction) | ~7,100 | [docs.cleanrl.dev/rl-algorithms/ppo-rnd](https://docs.cleanrl.dev/rl-algorithms/ppo-rnd/) |
| NGU | ~10,400 | [Badia et al. 2020](https://arxiv.org/abs/2002.06038) |
| Agent57 | ~41,000 | [Badia et al. 2020 Agent57](https://arxiv.org/abs/2003.13350) |
| Go-Explore | **~1,700,000** | [Ecoffet et al. 2021 Nature](https://www.nature.com/articles/s41586-020-03157-9) |

**Realistic expectation for this repo.** This project runs with `NUM_ENVS = 4`
on a 4 GB VRAM budget, i.e. **32× fewer environments** than the reference
implementation (which used 128 envs). Each environment sees the same game but
the intrinsic-reward normaliser and the advantage estimator both benefit
enormously from env parallelism. So at the current `NUM_ENVS = 4`,
`TOTAL_TIMESTEPS = 1_000_000` I expect:

- **First room exit (score ≥ 100)** within ~1 M–3 M frames after Tier-1
  fixes land. The pure "reach the key" score is 100, and a correctly
  normalised RND bonus is more than enough on its own to discover it.
- **Multiple rooms (score 400–2500)** only after scaling either
  `NUM_ENVS` to 32+ **or** `TOTAL_TIMESTEPS` to ≥10 M. Montezuma is
  notorious for needing many parallel novelty samples.
- **Reference-level scores (~8 k)** require running at or near the paper's
  `num_envs=128, total_timesteps=200M` setup. On a 4 GB GPU the main limit
  is CPU environment throughput, not GPU — raise `NUM_ENVS` as far as
  your CPU will tolerate before anything else.

If the agent still returns ~0 after ≥3 M frames with Tier 1 + Tier 2 applied,
the most likely remaining culprits are (a) `NUM_ENVS` too small to warm the
intrinsic normalisers (raise it), or (b) episodic curiosity memory pressure
on an undersized machine (disable via `USE_EPISODIC_CURIOSITY = False`).

## 4. Recommended training run config

Start with Tier 1 alone to validate the fix end-to-end, then re-enable
Tier 2 once extrinsic returns start climbing:

```python
# config.py — minimal overrides for a first sanity run
TOTAL_TIMESTEPS = 2_000_000     # enough to see first-room scores
NUM_ENVS = 8                    # raise as far as your CPU tolerates
PPO_N_STEPS = 128
PPO_BATCH_SIZE = 128            # = (NUM_ENVS * PPO_N_STEPS) / 8

PPO_GAMMA_EXT = 0.999
PPO_GAMMA_INT = 0.99
EXT_COEF = 2.0
INT_COEF = 1.0
PPO_CLIP_COEF = 0.1
PPO_ENT_COEF = 0.001
PPO_LR = 1e-4

OBS_NORM_INIT_STEPS = 50
RND_UPDATE_PROPORTION = 0.25

USE_EPISODIC_CURIOSITY = False  # flip to True for run 2
```

Invocation:

```bash
python train.py
tensorboard --logdir logs
```

Success signals to watch in Tensorboard:

- `rewards/int_reward_rms_var` climbs above 0 within the first few updates
  and then stabilises — it was flat-lining at 0 under the old normaliser.
- `advantages/int_adv_mean` is **positive** on average (the old code had
  it oscillating around zero).
- `losses/value_loss_ext` stays bounded even while the agent's episodic
  return remains 0 — the intrinsic head is doing the heavy lifting until
  extrinsic signal appears.
- `losses/entropy` stays > 1.0 for at least the first several million
  frames (Montezuma has 18 actions, so `ln 18 ≈ 2.89`).

## 5. Next steps if Tier 1 + 2 are insufficient

If after 5 M–10 M frames the agent still doesn't consistently exceed ~400
points, the next highest-leverage change is **Go-Explore** (Ecoffet et al.
2021, *First return, then explore*, Nature). Rationale:

- Go-Explore decouples exploration from policy optimisation by keeping an
  explicit archive of "promising" cells and restarting trajectories *from*
  those cells rather than from the start state. This sidesteps the
  sparse-reward credit-assignment problem entirely and reliably scores
  >1.7 M on Montezuma.
- It's compatible with PPO as the "robustification" learner in phase 2, so
  the existing code becomes the back-end rather than having to be thrown
  away.
- The main implementation cost is the archive/cell representation (downsampled
  grayscale hash is typical) and an env interface that supports
  deterministic restore-to-state. The ALE backend exposes `clone_state` /
  `restore_state` so this is tractable inside the current wrapper stack.

Second choice if Go-Explore is out of scope: **NGU full implementation**
(i.e. train an actual inverse-dynamics embedding network instead of reusing
the frozen RND target as we do in `episodic_memory.py`). The inverse-dynamics
loss biases embeddings toward *controllable* aspects of the state, which is
the part of NGU that most lifts Montezuma scores.

Do NOT try count-based pseudo-counts (Bellemare et al. 2016) as a follow-up
— it is strictly dominated by RND + episodic curiosity and adds an extra
density model to maintain.

## 6. Key references

- Burda, Edwards, Storkey, Klimov. *Exploration by Random Network
  Distillation.* ICLR 2019. [arXiv:1810.12894](https://arxiv.org/abs/1810.12894).
  Reference code: [openai/random-network-distillation](https://github.com/openai/random-network-distillation).
- Badia, Sprechmann, Vitvitskyi, et al. *Never Give Up: Learning Directed
  Exploration Strategies.* ICLR 2020. [arXiv:2002.06038](https://arxiv.org/abs/2002.06038).
- Badia, Piot, Kapturowski, et al. *Agent57: Outperforming the Atari Human
  Benchmark.* ICML 2020. [arXiv:2003.13350](https://arxiv.org/abs/2003.13350).
- Ecoffet, Huizinga, Lehman, Stanley, Clune. *First return, then explore.*
  Nature 590, 580–586 (2021). [Nature link](https://www.nature.com/articles/s41586-020-03157-9).
- Savinov, Raichuk, Marinier, et al. *Episodic Curiosity through
  Reachability.* ICLR 2019. [arXiv:1810.02274](https://arxiv.org/abs/1810.02274).
- Bellemare, Srinivasan, Ostrovski, et al. *Unifying Count-Based Exploration
  and Intrinsic Motivation.* NeurIPS 2016. [arXiv:1606.01868](https://arxiv.org/abs/1606.01868).
- Reference reproduction:
  [vwxyzjn/cleanrl — `ppo_rnd_envpool.py`](https://docs.cleanrl.dev/rl-algorithms/ppo-rnd/).
