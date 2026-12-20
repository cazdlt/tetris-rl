# AGENTS.md

## Entorno y comandos
- Gestor de paquetes: `uv` con `pyproject.toml` + `uv.lock` (`requires-python = ">=3.12,<3.13"`).
- Ejecutar scripts con `uv run python ...`.
- Para evitar que `matplotlib` reconstruya caché en `/Users/<user>/.matplotlib`, en entornos restringidos usar `MPLCONFIGDIR=/tmp/matplotlib`.
- Para ver ventanas GUI (`render=True` con `pyglet` / `nes-py`), ejecutar **fuera del sandbox**; dentro del sandbox los errores XPC de macOS (`hiservices-xpcservice` / `view-bridge`) impiden que la ventana se abra.

## Arquitectura y estado
- `rl/experiment.py`: framework de experimentos adaptado al API de `gymnasium` (`reset() -> (obs, info)`, `step() -> (obs, reward, terminated, truncated, info)`).
- `rl/agents/`: `QAgent` (solo espacios discretos), `RandomAgent`, `DeepQAgent` (stub).
- `rl/environments/`: solo `Tetris` (`TetrisA-v4`) y el protocolo `Environment` (entornos de juguete `FrozenLake`, `Taxi` y `Cartpole` eliminados).
- `nes-py/` y `gym-tetris/`: **tratados como código propio (vendored)**, instalados en modo editable vía `[tool.uv.sources]`. Contienen parches locales (sin upstream activo para Gymnasium 1.x): `mcpu=apple-m1`, `level`, `gymnasium` (`render_modes`/`render_mode`, `close()` idempotente, RNG vía `self.np_random`, sin `seed()` ni `reward_range`), y casts a `int` para NumPy 2.x.

## Problemas conocidos
- `rl/environments/tetris.py`: `TetrisGymEnv._get_reward()` retorna `420` fijo (pendiente de diseño).
- `nes-py` reutiliza el mismo buffer `self.screen` entre `reset()` y `step()`; `TetrisGymEnv` mitiga esto con `copy_screen=True` por defecto.

## Git
- Los commits locales usan firma SSH vía agente de 1Password.
