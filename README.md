# Tetris RL

Proyecto personal de experimentación con Reinforcement Learning aplicado a videojuegos (empezando por entornos clásicos de OpenAI Gym hasta llegar a NES Tetris).

## Estado actual

Detenido en mayo de 2022 (`e43e2bc`), justo al pasar de Q-learning tabular a la preparación para Deep Q-learning (PyTorch sobre GPU Apple Silicon / MPS).

### Implementado
- **Framework de experimentos** (`rl/experiment.py`): `Experiment`, `EpisodeResults` y `ExperimentResults` con control de semillas, exploración decreciente `(1 - episode / total_episodes) ** 0.5`, entrenamiento, evaluación y gráficas.
- **Agentes** (`rl/agents/`):
  - `QAgent`: Q-learning tabular funcional (solo para espacios discretos).
  - `RandomAgent`: agente aleatorio base.
  - `DeepQAgent`: stub (elige acciones aleatorias y `update_policy` es `pass`).
- **Entornos** (`rl/environments/`):
  - `FrozenLake` y `Taxi`: discretos, compatibles con `QAgent`.
  - `Cartpole`: agregado como paso intermedio para probar DQN antes de Tetris.
  - `Tetris`: registra `TetrisA-v4` sobre `gym-tetris` + `nes-py`.
- **Verificación MPS**: `notebooks/pytorch.ipynb` confirma que PyTorch detecta GPU M1 (`mps:0`) en Python 3.9.12.

## Cambios locales en submódulos (sin commitear)

- **`nes-py`**:
  - `setup.py`: cambia `-march=native` por `-mcpu=apple-m1` para compilar en Apple Silicon.
  - `requirements.txt` y `setup.py`: quita el límite superior de `pyglet<=1.5.11` (queda `pyglet>=1.4.0`).
  - `nes_py/nes_env.py` y `nes_py/wrappers/joypad_space.py`: agrega parámetro opcional `seed=None` a `reset()` y llama `self.seed(seed)`.
- **`gym-tetris`** (`gym_tetris/tetris_env.py`):
  - Agrega parámetro `level` al `__init__` y escribe el nivel en RAM (`0x0047` y `0x0047 + 0x0020`).
  - Guarda `self._seed` y agrega helpers `_game_mode`, `_set_level`, `_set_seed` y `_JOYPAD_BUTTON_MAP`.
  - Reescribe `_skip_start_screen()` y ajusta `_did_reset()` para avanzar menús y aplicar el nivel/semilla.

## Problemas conocidos

- `rl/environments/tetris.py`: `TetrisGymEnv._get_reward()` calcula `reward`, pero retorna `420` fijo al final.
- `main.py`: está configurado con `ENVIRONMENT = "cartpole"` usando `QAgent` (solo soporta espacios discretos) y el `print` dice `"training agent on frozen lake"`.
- `tetris.py` (raíz): desactualizado; llama `Experiment(env, sum_rewards=False)`, firma que ya no coincide con `rl/experiment.py`.
- `rl/environments/cartpole.py`: `solve_condition` verifica `result.last_reward == 20` (copiado de `Taxi`).
- No hay `pyproject.toml`, `requirements.txt` en la raíz ni tests.

## Notas de Obsidian

En el vault (`/Users/andreszamora/Documents/obsidian/`) había anotaciones de octubre de 2025:
- `personal/tech/Pufferlib - Tetris RL.md` (estado: investigación inicial) y `mercadolibre/diario/2025/10/2025-10-26.md`: explorar **[PufferLib](https://puffer.ai/)** como librería moderna de RL para entrenar un agente de Tetris (proyecto personal, no relacionado con MELI).

## Próximos pasos sugeridos

1. Decidir el stack: seguir con `gym-tetris`/`nes-py` (migrando a `uv` + `gymnasium`) o probar **PufferLib**.
2. Si se continúa con este código:
   - Arreglar `return reward` en `TetrisGymEnv._get_reward()`.
   - Corregir `Cartpole.solve_condition`, `main.py` y `tetris.py`.
   - Implementar `DeepQAgent` en PyTorch (primero sobre `CartPole`, luego `Tetris`).
   - Documentar/versionar dependencias en `pyproject.toml`.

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