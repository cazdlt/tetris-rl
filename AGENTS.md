# AGENTS.md

## Entorno y comandos
- Gestor de paquetes: `uv` con `pyproject.toml` + `uv.lock` (`requires-python = ">=3.13,<3.15"`, entorno local en Python 3.14).
- Ejecutar scripts con `uv run python ...`.
- Para evitar que `matplotlib` reconstruya caché en `/Users/<user>/.matplotlib`, en entornos restringidos usar `MPLCONFIGDIR=/tmp/matplotlib`.
- Para ver ventanas GUI (`render=True` con `pyglet` / `nes-py`), ejecutar **fuera del sandbox**; dentro del sandbox los errores XPC de macOS (`hiservices-xpcservice` / `view-bridge`) impiden que la ventana se abra.
- `uvx ruff` falla dentro del sandbox al crear temporales en `/Users/<user>/.local/share/uv/tools`; ejecutarlo fuera del sandbox (`BypassSandbox: true`).

## Arquitectura y estado
- `rl/experiment.py`: framework de experimentos adaptado al API de `gymnasium` (`reset() -> (obs, info)`, `step() -> (obs, reward, terminated, truncated, info)`), tracking de `score`/`lines` en `EpisodeResults`, schedule ε-greedy lineal con piso, `train()` (1 env) y `train_vectorized()` (`AsyncVectorEnv`), y guardado en `runs/*.jsonl` vía `ExperimentResults.save_jsonl(...)`.
- `rl/agents/`: `QAgent`, `RandomAgent`, `DeepQAgent` (`arch="nature" | "dueling" | "impala"`, `frame_stack=4`, ROI + `NEXT`, `ReplayBuffer` circular / `MultiEnvReplayBuffer`, Double DQN, checkpoints `save()`/`load()`), y `PPOAgent` (Actor-Critic `nature`/`impala` con inicialización ortogonal, GAE, clipped surrogate, bono de entropía y checkpoints).
- `main.py`: CLI para `DeepQAgent` (`--num-envs`, `--arch`, `--reward-mode`, `--frame-skip`, `--device`, etc.) con resumen de corrida, duraciones y checkpoints `best.pt`/`final.pt`.
- `train_ppo.py`: CLI para `PPOAgent` vectorizado (`AsyncVectorEnv`, `num_envs=8` por defecto, `~523–529 steps/s` en `mps`).
- `rl/environments/`: `Tetris` (`TetrisA-v4`) y `FrameSkip`. `TetrisGymEnv` hereda de `gym_tetris.TetrisEnv` (upstream) y encapsula `level`, `_skip_start_screen()`, `_did_reset()`, `copy_screen=True`, `make_vector_env(...)` (`AsyncVectorEnv`, `shared_memory=True`, `AutoresetMode.NEXT_STEP`) y `REWARD_MODES` (`lines`, `score`, `lines_height`, `score_height`, `all`, `survival_v1`, `survival_v2`, `survival_v3`, `survival_v4`, `custom`).
- `nes-py>=9.0.1` y `gym-tetris>=4.0.0` se instalan desde PyPI (wheels precompilados `arm64` para Python 3.13/3.14); los repos embebidos fueron eliminados.
- `EXPERIMENTS.md`: bitácora completa (Exp. 1–10). Con `frame_stack=4` y `batch_size=128`, **`mps` supera ampliamente a `cpu`** (`4.7×` en `impala`, `1.6×` en `dueling`). PPO vectorizado (`e=8`, `mps`) corre a **`~523–529 steps/s`** (`5.7×` más rápido que DQN 1-env). `survival_v3` evita el *reward hack* del pilar central (`NOOP`/`B`) observado en `v1`/`v2`/`v4`.

## Problemas conocidos
- `nes-py` reutiliza el mismo buffer `self.screen` entre `reset()` y `step()`; `TetrisGymEnv` mitiga esto con `copy_screen=True` por defecto.
- `TetrisGymEnv._get_custom_reward()` es un placeholder que retorna `0.0` hasta definir shaping propio.

## Git
- Los commits locales usan firma SSH vía agente de 1Password.
