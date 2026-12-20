# AGENTS.md

## Entorno y comandos
- Gestor de paquetes: `uv` con `pyproject.toml` + `uv.lock` (`requires-python = ">=3.13,<3.15"`, entorno local en Python 3.14).
- Ejecutar scripts con `uv run python ...`.
- Para evitar que `matplotlib` reconstruya caché en `/Users/<user>/.matplotlib`, en entornos restringidos usar `MPLCONFIGDIR=/tmp/matplotlib`.
- Para ver ventanas GUI (`render=True` con `pyglet` / `nes-py`), ejecutar **fuera del sandbox**; dentro del sandbox los errores XPC de macOS (`hiservices-xpcservice` / `view-bridge`) impiden que la ventana se abra.
- `uvx ruff` falla dentro del sandbox al crear temporales en `/Users/<user>/.local/share/uv/tools`; ejecutarlo fuera del sandbox (`BypassSandbox: true`).

## Arquitectura y estado
- `rl/experiment.py`: framework de experimentos adaptado al API de `gymnasium` (`reset() -> (obs, info)`, `step() -> (obs, reward, terminated, truncated, info)`), tracking de `score`/`lines` en `EpisodeResults` y guardado en `runs/*.jsonl` vía `ExperimentResults.save_jsonl(...)`.
- `rl/agents/`: `QAgent` (solo espacios discretos), `RandomAgent`, `DeepQAgent` (CNN Nature DQN, replay buffer, target network, Double DQN, Huber loss).
- `rl/environments/`: solo `Tetris` (`TetrisA-v4`) y el protocolo `Environment` (entornos de juguete `FrozenLake`, `Taxi` y `Cartpole` eliminados). `TetrisGymEnv` hereda de `gym_tetris.TetrisEnv` (upstream) y encapsula la lógica propia de selección de `level`, `_skip_start_screen()`, `_did_reset()`, `copy_screen=True` y `_get_reward()` con `REWARD_MODES` + hook `custom` (`_get_custom_reward()`).
- `nes-py>=9.0.1` y `gym-tetris>=4.0.0` se instalan desde PyPI (wheels precompilados `arm64` para Python 3.13/3.14); los repos embebidos fueron eliminados.
- `EXPERIMENTS.md`: bitácora de experimentos. En escala actual (`batch_size=32`, 1 entorno), `cpu` (~193 steps/s) supera a `mps` (~171 steps/s).

## Problemas conocidos
- `nes-py` reutiliza el mismo buffer `self.screen` entre `reset()` y `step()`; `TetrisGymEnv` mitiga esto con `copy_screen=True` por defecto.
- `TetrisGymEnv._get_custom_reward()` es un placeholder que retorna `0.0` hasta definir shaping propio.

## Git
- Los commits locales usan firma SSH vía agente de 1Password.
