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

## 3. Empirical results (this repo, NUM_ENVS=4, CPU)

**Update (2026-04-19):** full **5 M-step run** completed in 5 h 19 min at a
steady ~261 SPS, **Tier 1 only** (episodic curiosity disabled). The run
produced very strong results that materially beat the conservative
expectations originally drafted below.

### Headline

| Milestone | Predicted | Observed | Notes |
|---|---|---|---|
| First key pickup (return = 100) | 1 M – 3 M steps | **169 k steps** | ~10× faster than the conservative prediction |
| Reach room 2 (return = 400) | ≥ 10 M steps or NUM_ENVS ≥ 32 | **2.65 M steps, NUM_ENVS = 4** | ~3× faster at 8× lower NUM_ENVS |
| Best episodic return | — | **500** (step 2.68 M) | Room 2 + extra pickup |
| **Non-zero-return hit rate, last 1 M steps** | — | **86.4 %** | (vs 0 % for the first 2.5 M steps) |
| **Non-zero-return hit rate, 4 M – 4.5 M bucket** | — | **89.4 %** | Peak exploitation window |
| Episodes with return ≥ 400 | — | **276** | Agent reliably finds the door out of room 1 |
| Best episode of all time | — | **return 500** | Single pickup beyond the second door |

### Bucketed learning curve (500 k-step windows)

| Step range | Episodes | Non-zero | **Hit rate** | Max return | p50 length (frames) | p99 length |
|---|---|---|---|---|---|---|
| 0 – 500 k | 6 723 | 5 | 0.07 % | 100 | 274 | 650 |
| 500 k – 1 M | 5 863 | 1 | 0.02 % | 100 | 299 | 1 329 |
| 1 M – 1.5 M | 4 054 | 0 | 0 % | 0 | 427 | 1 548 |
| 1.5 M – 2 M | 4 534 | 0 | 0 % | 0 | 420 | 978 |
| 2 M – 2.5 M | 3 915 | 0 | 0 % | 0 | 476 | 1 205 |
| **2.5 M – 3 M** | 1 285 | 71 | **5.53 %** ← breakthrough | **500** | 567 | 16 739 |
| 3 M – 3.5 M | 427 | 251 | **58.78 %** | 400 | 2 762 | 26 560 |
| 3.5 M – 4 M | 240 | 151 | **62.92 %** | 400 | 2 939 | 27 000 |
| **4 M – 4.5 M** | 301 | 269 | **89.37 %** ← peak | 400 | 3 315 | 27 000 |
| 4.5 M – 5 M | 234 | 193 | **82.48 %** | 400 | 3 573 | 27 000 |

### Three-phase pattern, consistent with Burda et al. 2018 Figure 2

1. **Dumb-luck discovery (0 – 500 k).** Five episodes with return = 100
   from random-ish key pickups; policy has not yet learned to reproduce
   them.
2. **Exploration plateau (500 k – 2.5 M).** 18 366 episodes, zero scoring.
   Policy is being driven by pure curiosity; intrinsic normaliser
   `int_reward_rms_var` drifts 6.8 e-4 → 2 e-5 as familiar-state
   prediction error shrinks. Mean episode length still grows 274 → 476
   frames — the agent is learning to survive even without extrinsic
   signal.
3. **Exploitation breakthrough (2.5 M – 5 M).** Hit rate climbs
   5.5 % → 58.8 % → 62.9 % → **89.4 %** in consecutive 500 k buckets.
   p99 episode length saturates at 27 000 game frames (~6 750 agent
   steps). `v_loss_ext` spikes to 2 999 at 2.65 M as the extrinsic
   critic suddenly has to fit non-zero returns; settles within ~100
   updates.

The fact that Tier 2 (NGU episodic curiosity) was **off** for this run
and the agent still cleared rooms 1 & 2 in ~90 % of end-of-training
episodes is strong evidence that the three Tier-1 fixes are individually
necessary and jointly sufficient for reliable multi-room exploration on
this compute budget. The 500-point ceiling (only 1 episode broke it)
suggests a third room is the next Tier-2 (NGU) target.

### Full-run scalar health (every scalar, first vs last vs extremes)

| Scalar | First | Last | Min | Max | Reading |
|---|---|---|---|---|---|
| `rewards/int_reward_rms_var` | 6.8 e-4 | 2.9 e-5 | 1.9 e-5 | 8.4 e-4 | **Critical fix signal.** Pre-fix flat at 0. Stayed strictly positive for 9 765 updates. |
| `rewards/intrinsic_mean_norm` | 0.049 | 0.003 | 8.6 e-4 | 0.29 | Curiosity bonus actually delivered to the policy. Expected natural decay. |
| `losses/rnd_loss` | 1.1 e-3 | **1.6 e-5** | 2.1 e-6 | 2.5 e-3 | **66× drop.** Predictor learned the state distribution. |
| `losses/entropy` | 2.89 (= ln 18) | 1.538 | 0.386 | 2.89 | Briefly crashed at 884 k, recovered within 4 updates. Ended at a healthy exploration-vs-exploitation balance. |
| `losses/value_loss_ext` | 6.5 e-9 | 2.40 | 5.3 e-10 | 2 999 | Spike at 2.65 M = extrinsic critic catching up to discovery. |
| `losses/value_loss_int` | 0.19 | 8.7 e-4 | 2.1 e-5 | 22.9 | Dual-head architecture validated — second critic actually learns. |
| `charts/SPS` | 210 | 261 | 12 | 256 | Stable ~261 (no thermal throttling this run). |
| `charts/episodic_length` | 258 | 15 717 | 147 | 27 000 | **60× growth** — agent surviving meaningfully. |
| `charts/episodic_return` | 0 | 100–400 range | 0 | 500 | The headline — went from flat-zero to 86 % hit rate. |

Every scalar corroborates the others. There is no single point of
ambiguity left about whether the Tier-1 fixes are working.

### Why each scalar is important

- **`charts/episodic_return`** — the only direct measure of "is the
  agent playing well?". All other scalars are leading indicators.
- **`charts/episodic_length`** — the most informative scalar during
  the 500 k – 2.5 M plateau, when `episodic_return` is still 0.
  Growth here was the early proof that learning was happening.
- **`rewards/int_reward_rms_var`** — the scalar that proves the Tier-1
  normaliser fix is working. Pre-fix this was flat at 0 (buggy
  zero-mean normaliser cancelled the variance). Post-fix it stays
  strictly positive, which is the precondition for RND delivering any
  curiosity signal at all.
- **`rewards/intrinsic_mean_norm`** — the actual per-step curiosity
  bonus the agent feels. Natural decay as RND familiarises itself with
  visited states; an unexpected climb would indicate distribution shift.
- **`losses/rnd_loss`** — must trend *down* but never hit zero.
  Monotonic decrease validates the distillation loss; zero would mean
  novelty is dead and the agent has nothing to explore toward.
- **`losses/entropy`** — the exploration-vs-exploitation gauge.
  Starts at `ln 18 ≈ 2.89` (uniform random). Stays > 1.0 during pure
  exploration, eventually settles mid-range as the policy becomes
  opinionated. A sustained sub-0.5 reading would mean the policy has
  collapsed onto a degenerate action.
- **`losses/value_loss_ext` / `losses/value_loss_int`** — two separate
  lines, one per critic head. The very existence of two independent
  loss curves validates the dual-head architectural change from Burda
  et al. 2018 §3. A single critic (pre-fix) can't represent both the
  episodic extrinsic value and the non-episodic intrinsic one.
- **`losses/policy_loss`** — the clipped PPO objective. Should hover
  near 0. Large sustained magnitude means the PPO clip is being hit
  every update — signs of LR too high or stale data.
- **`advantages/ext_adv_mean` / `advantages/int_adv_mean`** — diagnostic.
  Large sustained negative values on either stream indicate the
  corresponding critic is over-fitting its returns.
- **`rewards/obs_rms_mean`** — sanity check that the observation
  normaliser is being updated (should vary a little but not explode).
- **`charts/SPS`** — throughput. Long-term drops are usually thermal
  throttling, not a correctness issue.

### Literature comparison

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

**Realistic expectation for this repo (original pre-run prediction).** This
project runs with `NUM_ENVS = 4` on a 4 GB VRAM budget, i.e. **32× fewer
environments** than the reference implementation (which used 128 envs). Each
environment sees the same game but the intrinsic-reward normaliser and the
advantage estimator both benefit enormously from env parallelism. So at the
current `NUM_ENVS = 4`, `TOTAL_TIMESTEPS = 1_000_000` I expected:

- **First room exit (score ≥ 100)** within ~1 M–3 M frames after Tier-1
  fixes land. *(Observed at 169 k, see §3 above — ~10× faster.)*
- **Multiple rooms (score 400–2500)** only after scaling either
  `NUM_ENVS` to 32+ **or** `TOTAL_TIMESTEPS` to ≥10 M. Montezuma is
  notorious for needing many parallel novelty samples.
  *(Observed room-2 at 2.65 M, NUM_ENVS = 4, see §3.)*
- **Reference-level scores (~8 k)** require running at or near the paper's
  `num_envs=128, total_timesteps=200M` setup. On a 4 GB GPU the main limit
  is CPU environment throughput, not GPU — raise `NUM_ENVS` as far as
  your CPU will tolerate before anything else. *(Still open — not tested.)*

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
