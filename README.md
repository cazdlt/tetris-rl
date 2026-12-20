# Tetris RL

Proyecto personal de experimentación con Reinforcement Learning aplicado a videojuegos (empezando por entornos clásicos de OpenAI Gym hasta llegar a NES Tetris).

## Estado actual

Reactivado en diciembre de 2026: migrado a **`gymnasium 1.4.0`**, **`numpy 2.5.5`** y **`uv` (`pyproject.toml` + `uv.lock`)** sobre Python 3.12. Los tres entornos (`Tetris`, `FrozenLake`, `CartPole`) verificados en headless con `RandomAgent`.

### Implementado
- **Framework de experimentos** (`rl/experiment.py`): `Experiment`, `EpisodeResults` y `ExperimentResults` con control de semillas, exploración decreciente `(1 - episode / total_episodes) ** 0.5`, entrenamiento, evaluación y gráficas (actualizado al API de 2 tuplas en `reset()` y 5 tuplas en `step()`).
- **Agentes** (`rl/agents/`):
  - `QAgent`: Q-learning tabular funcional (solo para espacios discretos).
  - `RandomAgent`: agente aleatorio base.
  - `DeepQAgent`: stub (elige acciones aleatorias y `update_policy` es `pass`).
- **Entornos** (`rl/environments/`):
  - `FrozenLake` y `Taxi`: discretos, compatibles con `QAgent`.
  - `Cartpole`: agregado como paso intermedio para probar DQN antes de Tetris.
  - `Tetris`: registra `TetrisA-v4` sobre `gym-tetris` + `nes-py`.
- **Verificación MPS**: `notebooks/pytorch.ipynb` confirma que PyTorch detecta GPU M1 (`mps:0`) en Python 3.9.12 (histórico; pendiente reinstalar PyTorch en el `.venv` 3.12).

## Entorno y dependencias (`uv`)

```bash
uv sync
uv run python ...
```

`pyproject.toml` fija `requires-python = ">=3.12,<3.13"` e instala:
- `gymnasium>=1.0.0`, `numpy>=2.0.0`, `matplotlib>=3.9.0`, `seaborn>=0.13.0`
- `nes-py` y `gym-tetris` como editables locales vía `[tool.uv.sources]`

## Repos embebidos y parches locales (`nes-py` y `gym-tetris`)

> [!WARNING]
> `nes-py` y `gym-tetris` **no son submódulos registrados** (no hay `.gitmodules`): son repos git embebidos cuyo `origin` sigue apuntando a `Kautenja/nes-py.git` y `Kautenja/gym-tetris.git`. El repo raíz solo guarda el puntero al hash de commit, **no su código**. Todos los parches viven únicamente de forma local en esta carpeta.
>
> Opciones para hacerlos portables: **vendorearlos** (quitar sus `.git` internos y trackear el código en el repo raíz) o **forkearlos** en GitHub y agregar `.gitmodules`.

### Parches de 2022 (commiteados: `nes-py` `686ae5f`, `gym-tetris` `166e76d`)
- **`nes-py`**:
  - `setup.py`: cambia `-march=native` por `-mcpu=apple-m1` para compilar en Apple Silicon.
  - `requirements.txt` y `setup.py`: quita el límite superior de `pyglet<=1.5.11` (queda `pyglet>=1.4.0`).
  - `nes_py/nes_env.py` y `nes_py/wrappers/joypad_space.py`: agrega parámetro opcional `seed=None` a `reset()`.
- **`gym-tetris`** (`gym_tetris/tetris_env.py`):
  - Agrega parámetro `level` al `__init__` y escribe el nivel en RAM (`0x0047` y `0x0047 + 0x0020`).
  - Guarda `self._seed` y agrega helpers `_game_mode`, `_set_level`, `_set_seed` y `_JOYPAD_BUTTON_MAP`.
  - Reescribe `_skip_start_screen()` y ajusta `_did_reset()` para avanzar menús y aplicar el nivel/semilla.

### Migración a `gymnasium` + NumPy 2.x (dic 2026)
- **`nes-py`**:
  - `nes_py/_rom.py`: castea `header[4]`, `header[5]` y `header[8]` a `int` para evitar `OverflowError` de `uint8` en NumPy 2.x.
  - `nes_py/nes_env.py` y `nes_py/wrappers/joypad_space.py`: migrados a `reset(seed=None, options=None) -> (obs, info)` (usando `super().reset(seed=seed)`) y `step() -> (obs, reward, terminated, truncated, info)`.
  - `setup.py`, `requirements.txt` y `nes_py/app/play_human.py`: `gym` → `gymnasium`.
- **`gym-tetris`**:
  - `gym_tetris/tetris_env.py`: en `_read_bcd` castea `self.ram[ram_idx]` a `int` para evitar `OverflowError` de `uint8` en NumPy 2.x.
  - `gym_tetris/_registration.py` y `gym_tetris/_app/cli.py`: `gym` → `gymnasium`.
- **Nota para DQN**: Gymnasium advierte que `nes-py` reutiliza el mismo buffer `self.screen` entre llamadas a `reset`/`step`; al guardar transiciones en un replay buffer habrá que hacer `.copy()`.

## Problemas conocidos

- `rl/environments/tetris.py`: `TetrisGymEnv._get_reward()` calcula `reward`, pero retorna `420` fijo al final.
- `main.py`: está configurado con `ENVIRONMENT = "cartpole"` usando `QAgent` (solo soporta espacios discretos) y el `print` dice `"training agent on frozen lake"`.
- `tetris.py` (raíz): desactualizado; llama `Experiment(env, sum_rewards=False)`, firma que ya no coincide con `rl/experiment.py`.
- `rl/environments/cartpole.py`: `solve_condition` verifica `result.last_reward == 20` (copiado de `Taxi`).
- No hay tests unitarios todavía.

## Notas de Obsidian

En el vault (`/Users/andreszamora/Documents/obsidian/`) había anotaciones de octubre de 2025:
- `personal/tech/Pufferlib - Tetris RL.md` (estado: investigación inicial) y `mercadolibre/diario/2025/10/2025-10-26.md`: explorar **[PufferLib](https://puffer.ai/)** como librería moderna de RL para entrenar un agente de Tetris (proyecto personal, no relacionado con MELI).

## Próximos pasos sugeridos

1. Hacer portables `nes-py` y `gym-tetris` (vendorearlos o crear forks + `.gitmodules`).
2. Arreglar `return reward` en `TetrisGymEnv._get_reward()`, `Cartpole.solve_condition`, `main.py` y `tetris.py`.
3. Decidir si implementar `DeepQAgent` en PyTorch sobre `gym-tetris` (agregando `torch` a `pyproject.toml`) o evaluar **PufferLib**.

## Referencias

OpenAI Gym:
https://www.gymlibrary.ml

Gym Tetris:
https://github.com/Kautenja/gym-tetris

NES Tetris RAM Map:
https://datacrystal.romhacking.net/wiki/Tetris_(NES):RAM_map

Q Learning:
https://towardsdatascience.com/reinforcement-learning-with-openai-d445c2c687d2

Deep Q:
https://www.youtube.com/watch?v=wrBUkpiRvCA&list=PLZbbT5o_s2xoWNVdDudn51XM8lOuZ_Njv&index=11
https://github.com/mswang12/minDQN/blob/main/minDQN.py

Métricas RL:
https://neptune.ai/blog/reinforcement-learning-agents-training-debug

Tetris AI:
https://github.com/nuno-faria/tetris-ai
https://www.youtube.com/watch?v=os4DcbpL0Nc

Cartpole Pytorch:
https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
https://towardsdatascience.com/deep-q-learning-for-the-cartpole-44d761085c2f

Pytorch M1:
https://pytorch.org/blog/introducing-accelerated-pytorch-training-on-mac/
https://pytorch.org/docs/master/notes/mps.html