# Codebase Explanation

This document describes the files in this project and their role in the
PPO + RND (+ optional NGU) agent for Montezuma's Revenge. The architecture
follows Burda et al. 2018 (*Exploration by Random Network Distillation*)
and Badia et al. 2020 (*Never Give Up*). For the full diagnosis and
research log, see [`RESEARCH_NOTES.md`](./RESEARCH_NOTES.md).

## `config.py`

All hyperparameters live here. Key groups:

- **General**: `ENV_NAME`, `DEVICE`, `SEED`, `TOTAL_TIMESTEPS`.
- **PPO**: `NUM_ENVS`, `PPO_N_STEPS`, `PPO_BATCH_SIZE`,
  `PPO_NUM_EPOCHS`, `PPO_GAE_LAMBDA`, `PPO_CLIP_COEF`,
  `PPO_ENT_COEF` (`0.001` — RND paper default for Montezuma),
  `PPO_VF_COEF`, `PPO_MAX_GRAD_NORM`, `PPO_LR`.
- **Dual-discount stream**: `PPO_GAMMA_EXT = 0.999` (extrinsic, episodic),
  `PPO_GAMMA_INT = 0.99` (intrinsic, non-episodic).
  `EXT_COEF = 2.0`, `INT_COEF = 1.0` for advantage mixing.
- **RND**: `RND_LR`, `RND_OUTPUT_SIZE`, `RND_UPDATE_PROPORTION = 0.25`,
  `OBS_NORM_INIT_STEPS = 50` (random-agent steps used to seed the
  observation normaliser before training begins).
- **NGU episodic curiosity (optional)**: `USE_EPISODIC_CURIOSITY`,
  `EPISODIC_MEMORY_SIZE`, `EPISODIC_K`, `EPISODIC_KERNEL_EPSILON`,
  `EPISODIC_CLUSTER_DISTANCE`, `EPISODIC_MAX_SIMILARITY`,
  `EPISODIC_REWARD_CAP`, `EPISODIC_RND_CAP`. The implementation follows
  Badia et al. 2020 §2.2, with memory size kept configurable for local
  CPU/RAM budgets.
- **Logging / saving**: `LOG_DIR`, `VIDEO_DIR`, `MODEL_PATH`.

Every non-obvious default has an inline citation pointing to the
originating paper or reference implementation.

## `env_wrapper.py`

Atari preprocessing wrappers — same pipeline DeepMind has used since
Mnih et al. 2015:

- `NoopResetEnv` — random no-ops at reset to add stochasticity.
- `MaxAndSkipEnv` — frame skip = 4 with max-pool over the last two
  frames (filters Atari's sprite flicker).
- `WarpFrame` — 84 × 84 grayscale.
- `FrameStack` — stacks 4 consecutive frames so the policy sees motion.
- `make_env(env_id, frame_stack_k, seed)` assembles the full stack.

The **policy** sees all 4 stacked frames. **RND** deliberately consumes
only the latest frame (see `rnd.py`) — this is load-bearing, and matches
the reference RND implementation.

## `ppo_agent.py`

Dual-value-head actor-critic. The architectural change from Burda et al.
2018 §3 that was added in this branch:

- Shared convolutional trunk (3 conv layers + 1 FC, orthogonal init,
  Appendix A.1).
- **Actor head** → softmax over 18 Atari actions.
- **Two critic heads**: `critic_ext` (extrinsic stream, γ = 0.999,
  episodic) and `critic_int` (intrinsic stream, γ = 0.99, non-episodic).
- `get_action_and_value(x)` returns `(action, log_prob, entropy,
  value_ext, value_int)` — **5-tuple**. This is a breaking API change
  vs the previous single-head version; any downstream code
  (e.g. `test_model.py`) has been updated accordingly.
- `get_value(x)` returns `(value_ext, value_int)`.

A single critic cannot represent both an extrinsic stream that must
survive per-episode resets and an intrinsic stream that must *not*
reset on `done`; splitting the head is how PPO + RND achieves long-
horizon credit assignment on Montezuma.

## `rnd.py`

Random Network Distillation module (Burda et al. 2018). Changes vs the
previous version:

- Takes `in_channels = 1`: RND consumes the **latest** grayscale frame
  only, not the full 4-frame stack. Prediction error on the stack is
  dominated by transient frame-stacking artefacts rather than genuine
  state novelty — reference impl does the same.
- **No internal `/255` division.** Observations arrive pre-normalised
  by the caller (`train.py`) using a running-mean/std estimator clipped
  to `[-5, 5]`, per §2.4 of the paper.
- Target network: frozen random projection. Predictor network:
  trainable, deeper FC head. `forward(x)` returns per-sample MSE
  (intrinsic reward). `update(x)` returns the mean MSE (predictor loss).

## `running_stats.py` (new)

Welford-style `RunningMeanStd` + `RewardForwardFilter`, both verbatim
ports from `openai/random-network-distillation`:

- `RunningMeanStd(shape=())`: incremental mean/variance estimator used
  for observation whitening and intrinsic-return variance.
- `RewardForwardFilter(gamma)`: per-env exponentially-discounted
  intrinsic-return estimate. Feeds the intrinsic `RunningMeanStd`
  during post-rollout normalisation.

These two classes fix the original bug where the code was subtracting
the batch mean of intrinsic rewards — which makes half of all "novel"
states *punishing* for the agent. The correct procedure (paper §2.4)
never subtracts the mean; it divides the raw bonus by the running std
of the discounted intrinsic returns.

## `episodic_memory.py` (new, optional)

Simplified NGU episodic novelty module (Badia et al. 2020 §2). It keeps
a per-env ring buffer of frozen RND-target embeddings for the current
episode, resets that memory on each episode boundary, and computes a
k-NN pseudo-count with the inverse kernel `K(x, y) = c / (d² / d_m² + c)`.
The resulting episodic reward is combined with the lifelong RND bonus via
NGU Eq. (1):

    r_i = r_episodic · clip(1 + r_lifelong, 1, L)

Gated by `USE_EPISODIC_CURIOSITY`. The full NGU paper also trains a
dedicated inverse-dynamics embedding; we reuse the frozen RND target
instead to avoid an extra network on a 4 GB VRAM budget.

## `train.py`

Main training loop, rewritten around the dual-stream pipeline:

1. **Init**: seeds, env, agent, RND, optimizers (fused Adam on CUDA,
   standard Adam otherwise), `obs_rms`, `rff_int`, `int_reward_rms`,
   optional `episodic_memory`.
2. **Observation normaliser seeding** — 50 random-agent steps populate
   `obs_rms` with realistic pixel statistics before the first RND
   forward pass (§2.4). Without this, initial RND loss is dominated by
   raw pixel-value differences rather than state novelty.
3. **Rollout loop** (`PPO_N_STEPS` steps × `NUM_ENVS` envs):
   - Policy step → `(action, logprob, v_ext, v_int)`.
   - Extract latest frame → `obs_rms.update(...)` → whiten → RND bonus.
   - Store the *raw* bonus (normalised after the rollout) plus, if
     enabled, the per-step NGU episodic multiplier.
   - Per-env episodic memory reset on `done`.
4. **Post-rollout intrinsic normalisation**:
   - Feed raw bonuses through `RewardForwardFilter` one timestep at a
     time (preserves exponential-discount order).
   - Update `int_reward_rms` from the filtered returns.
   - Divide raw bonus by `sqrt(int_reward_rms.var)`. If episodic is on,
     combine via NGU Eq. (1).
5. **Two independent GAE passes**:
   - Extrinsic: `γ = 0.999`, respects `done` masks.
   - Intrinsic: `γ = 0.99`, **ignores** `done` (novelty persists across
     episode resets). This matches the RND reference impl
     (`nextnew = 0.0  # No dones for intrinsic reward`).
6. **PPO update**: combined advantage `EXT_COEF · A_ext + INT_COEF ·
   A_int`, two independent value losses `v_loss = v_loss_ext + v_loss_int`,
   clip-objective policy loss, entropy bonus. RND predictor trained on
   `RND_UPDATE_PROPORTION = 0.25` of the rollout.
7. **Checkpoint**: strips the `_orig_mod.` prefix that `torch.compile`
   adds, so saved weights load cleanly into an uncompiled `PPOAgent`.

All rollout-buffer tensors are fp32 (not fp16 under AMP). PPO's ratio
and advantage arithmetic is too numerically sensitive for half-precision.

## `test_model.py`

Loads `MODEL_PATH` and rolls out the (eval-mode) policy for 1 000 steps.
Updated for the 5-tuple API:

```python
action, _, _, _, _ = agent.get_action_and_value(obs_tensor)
```

## `visualize.py`

Plots `charts/episodic_return` from the latest run in `logs/` using
TensorBoard's `event_accumulator`. Read-only — not for live rollouts.

## Understanding the Tensorboard graphs

Run `tensorboard --logdir logs` and drag these onto the dashboard.
Suggested smoothing ≈ 0.6.

### Primary learning signals

#### `charts/episodic_return`
The headline. Flat at 0 is expected for 100 k–2 M steps; a single jump
to 100 means the agent reached the key. Jumps to 400 = room 2.
In the full **5 M-step run**, first 100 appeared at step 169 k, the
first 400 at 2.65 M, and the non-zero hit rate climbed from 0 %
(steps 0–2.5 M) → 5.5 % (2.5 M–3 M, first breakthrough) → 58.8 % →
62.9 % → **89.4 %** (4 M–4.5 M) → 82.5 % (4.5 M–5 M). Best return
500, 276 episodes scored ≥ 400. See
[`RESEARCH_NOTES.md`](./RESEARCH_NOTES.md) §3 for the full bucketed
table.

#### `charts/episodic_length`
Proxy for *not dying*. In the 5 M run this grew from a p50 of
274 frames (first 500 k steps) to **3 573 frames** (4.5 M–5 M
bucket), with a **max of 27 000 frames** — the agent is routinely
surviving the full environment time-limit by end of training. A
strong indicator of learning even when `episodic_return` is still 0.

### Exploration health

#### `rewards/int_reward_rms_var`
Variance of the intrinsic-return normaliser. **Must stay > 0**. The
pre-fix code had a broken zero-mean normaliser that made this scalar
flat at 0 (and half the intrinsic rewards negative). In the 5 M run
this stayed in the 2 e-5 to 7 e-4 range throughout — never flatlined
at zero, confirming the normaliser fix held all the way through.

#### `rewards/intrinsic_mean_norm`
The normalised curiosity bonus actually delivered to the critic.
Should be small (≈ 0.005–0.1) but non-zero. Drops naturally as RND
learns the visited state distribution.

#### `exploration/episodic_reward_mean`
Only active when `USE_EPISODIC_CURIOSITY=True`. This is the NGU
same-episode novelty term before the lifelong RND multiplier is applied.
It is high for embeddings far from the current episode memory and lower
when the agent loops through already-visited states.

#### `exploration/lifelong_multiplier_mean`
The clipped RND-based multiplier from NGU Eq. (1). It boosts episodic
novelty for states that are also globally unfamiliar and is capped by
`EPISODIC_RND_CAP`.

#### `rewards/obs_rms_mean`
Mean pixel value tracked by the observation normaliser. Essentially
constant — sanity check that `obs_rms` is being updated.

### Losses

#### `losses/rnd_loss`
Predictor MSE. Must trend *down* (predictor fitting the distribution)
but never hit zero (dead novelty). In the 5 M run: start ≈ 1.1 e-3,
end ≈ 3–4 e-5 — **roughly 30× reduction** over the run, bottoming
out in the intended range (not pinned at zero).

#### `losses/value_loss_ext`, `losses/value_loss_int`
**Two separate lines** — one per critic head. `value_loss_ext` will
spike sharply the moment extrinsic reward first appears (critic chasing
the newly non-zero return). In the 5 M run it peaked at **2 999**
around step 2.65 M (the 400-return room-2 discovery) and then settled
as the critic converged on the new higher-value distribution.

#### `losses/policy_loss`
Clipped PPO objective. Hovers around 0 ± small noise. Large sustained
magnitudes indicate the ratio is saturating the clip — the clip coef,
learning rate, or entropy coef may need attention.

#### `losses/entropy`
At initialisation: `ln 18 ≈ 2.89` (max entropy over 18 Atari actions).
Should stay above ~1.0 for at least the first several M steps. In the
empirical run it crashed to **0.386** at step 884 k (near-deterministic
policy) but recovered to 2.085 four updates later — an acceptable,
self-correcting perturbation. A sustained dip below 0.5 lasting many
updates would mean the policy has collapsed.

### Advantage diagnostics

#### `advantages/ext_adv_mean`, `advantages/int_adv_mean`
Per-stream GAE means. The intrinsic advantage is usually small and
slightly positive; the extrinsic advantage is near zero early and
spikes when extrinsic reward is discovered. Large sustained negative
values on either indicate the corresponding critic has over-fit.

### Throughput

#### `charts/SPS`
Steps per second. Hardware-dependent. Watch for degradation — in the
empirical run SPS drifted 232 → 86 due to CPU thermal throttling over
a long uninterrupted run. If it stabilises below ~100 on this hardware,
consider pausing/cooling or dropping `NUM_ENVS`.

## Knowing when training is complete

1. Console prints `Model saved to montezuma_agent.pth`.
2. The `train.py` process exits cleanly.
3. TensorBoard scalars stop updating.

Early Ctrl-C will **not** save a checkpoint — the save is at the very
end of training. Add a mid-training save hook if you plan to kill runs
manually.

## `requirements.txt`

Python deps. Install with `pip install -r requirements.txt` inside a
venv. See `README.md` for full setup.
