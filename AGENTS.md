# AGENTS.md

## Entorno y comandos
- Gestor de paquetes: `uv` con `pyproject.toml` + `uv.lock` (`requires-python = ">=3.13,<3.15"`, entorno local en Python 3.14).
- Ejecutar scripts con `uv run python ...`.
- Para evitar que `matplotlib` reconstruya caché en `/Users/<user>/.matplotlib`, en entornos restringidos usar `MPLCONFIGDIR=/tmp/matplotlib`.
- Para ver ventanas GUI (`render=True` con `pyglet` / `nes-py`), ejecutar **fuera del sandbox**; dentro del sandbox los errores XPC de macOS (`hiservices-xpcservice` / `view-bridge`) impiden que la ventana se abra.
- `uvx ruff` falla dentro del sandbox al crear temporales en `/Users/<user>/.local/share/uv/tools`; ejecutarlo fuera del sandbox (`BypassSandbox: true`).

## Arquitectura y estado
- `rl/experiment.py`: framework de experimentos adaptado al API de `gymnasium` (`reset() -> (obs, info)`, `step() -> (obs, reward, terminated, truncated, info)`), tracking de `score`/`lines` en `EpisodeResults`, schedule ε-greedy lineal con piso, `train()` (1 env) y `train_vectorized()` (`AsyncVectorEnv`), y guardado en `runs/*.jsonl` vía `ExperimentResults.save_jsonl(...)`.
- `rl/agents/`: `QAgent`, `RandomAgent`, `DeepQAgent` (`arch="nature" | "dueling" | "impala"`, `frame_stack=4`, ROI + `NEXT`, `ReplayBuffer` circular / `MultiEnvReplayBuffer`, Double DQN, checkpoints `save()`/`load()`), `PPOAgent` (Actor-Critic `nature`/`impala` con inicialización ortogonal, GAE, clipped surrogate, bono de entropía y checkpoints), y `AfterstateAgent` (`arch="resnet"` `KataGoAfterstateNet` con bloques residuales + Global/Row/Col Pooling, o `arch="cnn"`, `AfterstateReplayBuffer`, Polyak soft target, 1-ply y 2-ply lookahead).
- `main.py`: CLI para `DeepQAgent` (`--num-envs`, `--arch`, `--reward-mode`, `--frame-skip`, `--device`, etc.) con resumen de corrida, duraciones y checkpoints `best.pt`/`final.pt`.
- `train_ppo.py`: CLI para `PPOAgent` vectorizado (`AsyncVectorEnv`, `num_envs=8` por defecto, `--tap-release`, evaluación dual greedy y estocástica, `~517–529 steps/s` en `mps`).
- `train_afterstate.py`: CLI para `AfterstateAgent` sobre `TetrisPlacementEnv` o `SimTetrisPlacementEnv` (`--sim`, evaluación siempre en NES real, `--two-ply-test`, `--reward-mode nes|quadratic`, `--resume`).
- `rl/environments/`: `Tetris` (`TetrisA-v4`), `FrameSkip` (con `tap_release` opcional) y `placements.py` (`PIECE_OFFSETS`/`ROTATE_A`/`ROTATE_B` exactos de NES RAM, `enumerate_placements()` por BFS con *tucks* y *T-spins* verificado `100.0%` vs. NES real, `TetrisPlacementEnv` *closed-loop* y `SimTetrisPlacementEnv` 1:1 en NumPy). `TetrisGymEnv` hereda de `gym_tetris.TetrisEnv` (upstream) y encapsula `level`, `_skip_start_screen()`, `_did_reset()`, `copy_screen=True`, `make_vector_env(...)` (`AsyncVectorEnv`, `shared_memory=True`, `AutoresetMode.NEXT_STEP`) y `REWARD_MODES` (`lines`, `score`, `lines_height`, `score_height`, `all`, `survival_v1`–`survival_v5`, `custom`).
- `nes-py>=9.0.1` y `gym-tetris>=4.0.0` se instalan desde PyPI (wheels precompilados `arm64` para Python 3.13/3.14); los repos embebidos fueron eliminados.
- `EXPERIMENTS.md` y `NOTES.md`: bitácora completa (Exp. 1–16) y notas técnicas/gotchas. Con `frame_stack=4` y `batch_size=128`, **`mps` supera ampliamente a `cpu`**. En control puro, `PPO Nature + survival_v3 + tap_release` (`~517 steps/s`) rompe el colapso en `greedy` (`14` líneas en `512k` pasos). En macro-acciones, `AfterstateAgent` (`KataGoAfterstateNet`, Exp. 16) logró **`4.40` líneas/ep en 1-ply y `10.90` líneas/ep en 2-ply (`max=21`) en el NES real** sin reward shaping manual.

## Problemas conocidos
- `nes-py` reutiliza el mismo buffer `self.screen` entre `reset()` y `step()`; `TetrisGymEnv` mitiga esto con `copy_screen=True` por defecto.
- `TetrisGymEnv._get_custom_reward()` es un placeholder que retorna `0.0` hasta definir shaping propio.

## Git
- Los commits locales usan firma SSH vía agente de 1Password.
