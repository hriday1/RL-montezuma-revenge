#!/usr/bin/env python3
"""
Load the trained checkpoint and evaluate it end-to-end.

Runs `EVAL_STEPS` environment steps, logs every episode's return, saves an
mp4 of the full rollout to `videos/test_rollout.mp4`, and writes summary
statistics to `eval_results.json`. Uses the dual-value-head API from
`PPOAgent.get_action_and_value` (5-tuple return). See `ppo_agent.py`.

Requires `imageio` + `imageio-ffmpeg` (already in requirements.txt) to
write the video.
"""

import json
import os
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np
import torch

import ale_py  # noqa: F401 — registers ALE envs on import

import config
from env_wrapper import make_env
from ppo_agent import PPOAgent


# A trained agent survives long episodes (p99 length ≈ 27k game frames ≈ 6.7k
# agent steps), so we need enough steps to complete a handful. 20k agent steps
# is ~80k game frames ≈ 20 episodes at end-of-training typicals.
EVAL_STEPS = 20000
# Hard cap on episodes — stop early once we've seen this many so we don't wait
# forever if the agent learned to survive indefinitely.
MAX_EPISODES = 20
# mp4 requires the optional `imageio-ffmpeg` dep; gif is built into imageio
# and is plenty for an eval rollout of a few thousand frames.
VIDEO_PATH = Path(config.VIDEO_DIR) / "test_rollout.mp4"
GIF_FALLBACK = Path(config.VIDEO_DIR) / "test_rollout.gif"
STATS_PATH = Path("eval_results.json")


def _load_checkpoint(agent: PPOAgent) -> None:
    """Load weights, stripping any `_orig_mod.` prefix left by torch.compile."""
    raw = torch.load(config.MODEL_PATH, map_location=config.DEVICE)
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in raw.items()}
    missing = agent.load_state_dict(cleaned, strict=False)
    if missing.missing_keys:
        print(f"⚠️  missing keys when loading: {missing.missing_keys}")
    if missing.unexpected_keys:
        print(f"⚠️  unexpected keys ignored: {missing.unexpected_keys}")


def test_trained_model() -> None:
    """Evaluate the saved model, save a video, and write summary stats."""
    if not torch.cuda.is_available():
        print("CUDA not available, using CPU")

    # The preprocessing pipeline is used for policy observations.
    env_fn = make_env(config.ENV_NAME, config.FRAME_STACK, seed=42)
    env = gym.vector.SyncVectorEnv([env_fn])

    agent = PPOAgent(env).to(config.DEVICE)

    try:
        _load_checkpoint(agent)
        print(f"✅ Successfully loaded model from {config.MODEL_PATH}")
    except FileNotFoundError:
        print(f"❌ Model file not found: {config.MODEL_PATH}")
        print("Please train the model first by running: python train.py")
        return

    # A second, raw env (no frame stacking / grayscale) driven in lockstep
    # with the policy env, for recording human-readable RGB video.
    raw_env = gym.make(config.ENV_NAME, render_mode="rgb_array")
    raw_env.reset(seed=42)

    agent.eval()
    obs, _ = env.reset(seed=42)

    VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        writer = imageio.get_writer(str(VIDEO_PATH), fps=30)
        active_video_path = VIDEO_PATH
    except (ValueError, OSError) as exc:
        # imageio-ffmpeg missing — fall back to a GIF that works out of the box.
        print(f"ℹ️  mp4 backend unavailable ({exc}); writing GIF instead.")
        writer = imageio.get_writer(str(GIF_FALLBACK), mode="I", fps=30)
        active_video_path = GIF_FALLBACK

    episodes = []
    current_reward = 0.0
    current_length = 0

    print(f"🎮 Evaluating agent for {EVAL_STEPS} steps...")
    with torch.no_grad():
        for _ in range(EVAL_STEPS):
            obs_tensor = torch.as_tensor(obs, dtype=torch.uint8, device=config.DEVICE)
            # Dual-value-head API returns 5 values — see ppo_agent.PPOAgent.
            action, _, _, _, _ = agent.get_action_and_value(obs_tensor)
            act = int(action.cpu().numpy()[0])

            obs, reward, terminated, truncated, _info = env.step(np.array([act]))
            current_reward += float(reward[0])
            current_length += 1

            # Advance the raw env for the video frame.
            _frame_obs, _r, raw_term, raw_trunc, _raw_info = raw_env.step(act)
            writer.append_data(raw_env.render())
            if raw_term or raw_trunc:
                raw_env.reset()

            done = bool(terminated[0] or truncated[0])
            if done:
                print(f"  episode: return={current_reward:.0f}  length={current_length}")
                episodes.append({"return": current_reward, "length": current_length})
                current_reward = 0.0
                current_length = 0
                obs, _ = env.reset()
                if len(episodes) >= MAX_EPISODES:
                    print(f"  reached MAX_EPISODES={MAX_EPISODES}; stopping early.")
                    break

    writer.close()
    env.close()
    raw_env.close()

    returns = [e["return"] for e in episodes]
    nonzero = [r for r in returns if r > 0]
    summary = {
        "eval_steps": EVAL_STEPS,
        "episodes": len(episodes),
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "max_return": float(np.max(returns)) if returns else 0.0,
        "nonzero_episodes": len(nonzero),
        "hit_rate": len(nonzero) / len(episodes) if episodes else 0.0,
        "return_counts": {str(int(r)): returns.count(r) for r in sorted(set(returns))},
        "video_path": str(active_video_path),
        "checkpoint": config.MODEL_PATH,
    }
    STATS_PATH.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 48)
    print(f"Episodes:         {summary['episodes']}")
    print(f"Mean return:      {summary['mean_return']:.1f}")
    print(f"Max return:       {summary['max_return']:.0f}")
    print(f"Non-zero / hit:   {summary['nonzero_episodes']}"
          f" ({summary['hit_rate']*100:.1f}%)")
    print(f"Return counts:    {summary['return_counts']}")
    print(f"Video saved to:   {active_video_path}")
    print(f"Stats saved to:   {STATS_PATH}")
    print("=" * 48)
    print("✅ Model test completed successfully!")


if __name__ == "__main__":
    try:
        test_trained_model()
    except Exception as exc:  # pragma: no cover — script entry point
        import traceback

        print(f"❌ Error during model testing: {exc}")
        traceback.print_exc()
