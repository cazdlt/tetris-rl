# AGENTS.md

## Entorno y comandos
- Gestor de paquetes: `uv` con `pyproject.toml` + `uv.lock` (`requires-python = ">=3.12,<3.13"`).
- Ejecutar scripts con `uv run python ...`.
- Para evitar que `matplotlib` reconstruya caché en `/Users/<user>/.matplotlib`, en entornos restringidos usar `MPLCONFIGDIR=/tmp/matplotlib`.
- Para ver ventanas GUI (`render=True` con `pyglet` / `nes-py`), ejecutar **fuera del sandbox**; dentro del sandbox los errores XPC de macOS (`hiservices-xpcservice` / `view-bridge`) impiden que la ventana se abra.

## Arquitectura y estado
- `rl/experiment.py`: framework de experimentos adaptado al API de `gymnasium` (`reset() -> (obs, info)`, `step() -> (obs, reward, terminated, truncated, info)`).
- `rl/agents/`: `QAgent` (solo espacios discretos), `RandomAgent`, `DeepQAgent` (stub).
- `rl/environments/`: `FrozenLake`, `Taxi`, `Cartpole`, `Tetris` (`TetrisA-v4`).
- `nes-py/` y `gym-tetris/`: repos git embebidos (sin `.gitmodules`) instalados en modo editable vía `[tool.uv.sources]`. Sus parches locales (`mcpu=apple-m1`, `level`/`seed`, `gymnasium`, casts a `int` para NumPy 2.x) viven **solo localmente**.

## Problemas conocidos
- `rl/environments/tetris.py`: `TetrisGymEnv._get_reward()` retorna `420` fijo.
- `rl/environments/cartpole.py`: `solve_condition` verifica `result.last_reward == 20`.
- `main.py`: usa `ENVIRONMENT = "cartpole"` con `QAgent` (incompatible con espacio continuo).
- `tetris.py` (raíz): desactualizado respecto a la firma de `Experiment`.
- `nes-py` reutiliza el mismo buffer `self.screen` entre `reset()` y `step()`: al guardar observaciones en un replay buffer hay que hacer `.copy()`.

## Git
- Los commits locales usan firma SSH vía agente de 1Password.
