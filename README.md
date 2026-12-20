# Tetris RL

Proyecto personal de experimentación con Reinforcement Learning aplicado a videojuegos (empezando por entornos clásicos de OpenAI Gym hasta llegar a NES Tetris).

## Estado actual

Reactivado en diciembre de 2026: migrado a **`gymnasium 1.4.0`**, **`nes-py 9.0.1`**, **`gym-tetris 4.0.0`**, **`numpy 2.5.5`** y **`uv` (`pyproject.toml` + `uv.lock`)** sobre Python 3.14 (wheels precompilados `arm64`, sin repos embebidos). `Tetris` verificado en vivo (`render_mode="human"`, nivel 18) con `RandomAgent`.

### Implementado
- **Framework de experimentos** (`rl/experiment.py`): `Experiment`, `EpisodeResults` y `ExperimentResults` con control de semillas, exploración decreciente `(1 - episode / total_episodes) ** 0.5`, entrenamiento, evaluación y gráficas (actualizado al API de 2 tuplas en `reset()` y 5 tuplas en `step()`).
- **Agentes** (`rl/agents/`):
  - `QAgent`: Q-learning tabular funcional (solo para espacios discretos).
  - `RandomAgent`: agente aleatorio base.
  - `DeepQAgent`: stub (elige acciones aleatorias y `update_policy` es `pass`).
- **Entornos** (`rl/environments/`):
  - `Tetris`: registra `TetrisA-v4` sobre `gym-tetris` + `nes-py` upstream.
- **Verificación MPS**: `notebooks/pytorch.ipynb` confirma que PyTorch detecta GPU M1 (`mps:0`) en Python 3.9.12 (histórico; pendiente reinstalar PyTorch en el `.venv` 3.14).

## Entorno y dependencias (`uv`)

```bash
uv sync
uv run python ...
```

`pyproject.toml` fija `requires-python = ">=3.13,<3.15"` e instala desde PyPI:
- `gym-tetris>=4.0.0`, `nes-py>=9.0.1`, `gymnasium>=1.0.0`, `numpy>=2.0.0`, `matplotlib>=3.9.0`, `seaborn>=0.13.0`

## Lógica propia sobre `gym-tetris`

Los repos embebidos `nes-py/` y `gym-tetris/` fueron eliminados tras confirmar que upstream ya es nativo para Gymnasium 1.x y NumPy 2.x.

La lógica custom de selección de nivel se movió a `TetrisGymEnv` en `rl/environments/tetris.py`:
- Parámetro `level` y escritura en RAM (`0x0047` y `0x0047 + 0x0020`).
- Helpers `_game_mode`, `_sample_seed`, `_set_level`, `_set_seed` y `_JOYPAD_BUTTON_MAP`.
- Overrides de `_skip_start_screen()` y `_did_reset()` para avanzar menús y aplicar nivel/semilla.
- `copy_screen=True` por defecto, ya que `nes-py` reutiliza el mismo buffer `self.screen` entre `reset()` y `step()`.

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

1. Arreglar `return reward` en `TetrisGymEnv._get_reward()` y actualizar `tetris.py`.
2. Decidir si implementar `DeepQAgent` en PyTorch sobre `gym-tetris` (agregando `torch` a `pyproject.toml`) o evaluar **PufferLib**.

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