# Bitácora de experimentación — Tetris RL

Registro cronológico de experimentos, configuraciones y métricas observadas.

## Entorno base

- Python `3.14.8` (`requires-python = ">=3.13,<3.15"`)
- `gymnasium==1.4.0`, `nes-py==9.0.1`, `gym-tetris==4.0.0`, `torch==2.16.0`, `numpy==2.5.5`
- Repos embebidos `nes-py/` y `gym-tetris/` eliminados (commits `c509954` y `5cec8f0`).

## Pre-Experimento 1 — Historia inicial, migración y herramientas evaluadas

Contexto previo al primer entrenamiento (sesiones `01–04`, commits `be8ebd2` → `5cec8f0`):

- **Estado heredado de 2022 (`e43e2bc`):** `DeepQAgent` era un stub, `main.py` combinaba `CartPole` (continuo) con `QAgent` (tabular), `Cartpole.solve_condition` verificaba `last_reward == 20`, el `.so` de `nes-py` estaba compilado para Python `3.9` (entorno inexistente) y `TetrisGymEnv._get_reward()` literalmente retornaba **`420` fijo**.
- **Migración a `gymnasium` + `uv` + NumPy 2.x (`f78ed56`, `795ba17`):** al levantar Python `3.12` aparecieron dos `OverflowError: uint8` por NumPy 2.x (`nes_py/_rom.py` y `gym_tetris/tetris_env.py::_read_bcd`). Se parchearon ambos repos embebidos pensando que estaban abandonados, se eliminaron los entornos de juguete (`FrozenLake`, `Taxi`, `CartPole`), se fijó `copy_screen=True` en `TetrisGymEnv` (`~0.051 ms` por frame `240×256×3` `uint8`, ~`184 KB`) y se verificó `check_env` sin warnings.
- **Giro con upstream (`c509954`, `5cec8f0`):** al revisar los remotos de `Kautenja`, upstream sí había revivido (**`nes-py 9.0.1`** jun 2026 y **`gym-tetris 4.0.0`**, nativos en `gymnasium 1.x` con wheels precompilados `macosx_11_0_arm64` para Python `3.13/3.14`). Se movió únicamente la lógica propia (`level`, `_set_level`, `_skip_start_screen`, `_did_reset`) a `TetrisGymEnv` y se eliminaron los repos embebidos.
- **Gotchas de entorno/sandbox:** abrir ventanas GUI (`render=True` con `pyglet`) falla en entornos macOS restringidos por errores XPC (`hiservices-xpcservice` / `view-bridge`), y `uvx ruff` requiere permisos de escritura en el caché de herramientas de `uv`.
- **Tracking (`JSONL` vs `MLflow` / `Aim` / `Trackio`):** se descartaron `MLflow`, `Aim` y `Trackio` por sobrecarga/dependencias innecesarias para un proyecto local sin interés en curvas en vivo; se eligió `JSONL` + `matplotlib`/`seaborn`.
- **Evaluación de `PufferLib` (descartado):** su stack rápido (`PuffeRL` / `Ocean`) usa C/CUDA para Linux + NVIDIA y **no tiene kernels MPS en Apple Silicon**. Además, no acelera `nes-py` por sí solo (su velocidad proviene de entornos propios en C/CUDA).
- **Restricción de juego competitivo en vivo:** la lectura de RAM (`self._board`) se usa **únicamente** en entrenamiento / *reward shaping*. En inferencia real el agente no debe leer RAM oculta (LFSR, contadores internos de gravedad/DAS/ARE), solo información visible en pantalla/HUD (`BOARD_ROI`, `NEXT_PIECE_ROI`, `LEVEL`).
- **Google Colab A100 (evaluado en sesión `11`, post-Exp. 16):** no hay integración directa para lanzar runtimes desde aquí. Según el profiling, **sí rinde para `AfterstateAgent --sim`** (`>90%` del tiempo es `opt_step` en GPU vs `0.51 ms/pc` del simulador; además CUDA + TF32 + `torch.compile` sí aceleran allí) y **aporta muy poco para PPO con NES real** (el cuello de botella son los workers CPU de `nes-py`).

### Comparación `AsyncVectorEnv` vs. `nes_py.VectorNESEmulator`

| Aspecto | `gymnasium.vector.AsyncVectorEnv` *(elegido)* | `nes_py.VectorNESEmulator` *(descartado por ahora)* |
| --- | --- | --- |
| **Paralelismo** | `N` procesos Python + `shared_memory` para RGB | `N` emuladores C++ en **un solo proceso** |
| **Overhead IPC** | Medio (`Pipe` por step + copia a `shared_memory`) | **Cero** IPC Python |
| **Compatibilidad con `TetrisGymEnv`** | **100% inmediata** (reusa `level`, `survival_v*`, `FrameSkip`, `JoypadSpace`) | Requiere reimplementar `_skip_start_screen()`, `_did_reset()`, `JoypadSpace` y `survival_v*` sobre `ram_values()` |
| **Aislamiento de fallos** | Un worker muerto no tumba el resto | Todo vive en el mismo proceso |
| **Cuándo conviene** | Iterar rápido (`4–8` envs) | Si IPC pasa a ser cuello de botella (`16–64` envs en PPO) |

### Decisiones de arquitectura, ideas discutidas y descartadas

- **ViT / Transformer puro desde cero sobre píxeles `84×84` (descartado):** sin sesgo inductivo espacial gasta demasiadas muestras aprendiendo bordes y bloques; se priorizó `Nature` → `IMPALA` → `ResNet-KataGo`.
- **Híbrido `ResNet + Row-Transformer` (pendiente):** tratar las 20 filas como 20 tokens (atención `20×20` barata) para capturar dependencias largas verticales; quedó en espera frente a `KataGoAfterstateNet` y `Afterstate PPO`.
- **Separación `EXPERIMENTS.md` vs. `NOTES.md`:** `EXPERIMENTS.md` registra la cronología, resultados y plan de experimentos; `NOTES.md` solo *gotchas* y referencia técnica viva.
- **Eficiencia medida por *tiempo de reloj*, no por piezas:** se descartó meter búsqueda `2-ply` estilo Gumbel dentro del *training loop* por costar `~5–8×` más tiempo de pared por pieza.
- **`early stopping` en Afterstate TD (descartado):** en este régimen suelen aparecer mesetas largas seguidas de saltos, así que un corte automático arriesga frenar antes de tiempo.
- Variantes de reward expuestas en `rl/environments/tetris.py` (`REWARD_MODES`). `TetrisGymEnv._get_reward()` despacha según `reward_mode`:
  - `lines`: solo líneas completadas *(upstream)*.
  - `score`: solo delta de puntaje *(upstream)*.
  - `lines_height` *(default)*: líneas completadas − incremento de altura del tablero *(upstream)*.
  - `score_height`: delta de puntaje − incremento de altura del tablero *(upstream)*.
  - `all`: líneas + puntaje − incremento de altura *(upstream)*.
  - `survival_v1`: shaping con deltas de tablero en RAM (`_board_metrics`: `aggregate_height`, `holes`, `bumpiness`), presión de tiempo por paso, bono cuadrático por líneas y penalización por game over.
  - `survival_v2`: corrige el *reward hacking* de `survival_v1` (suicidio rápido + soft-drop): quita `-0.001`/frame y `d_score`, da `+0.5` al fijar cada pieza (no por frame → evita *stalling*), deltas simétricos de `holes`/`bumpiness`/`agg_height`, `+10.0 * d_lines²` y `-10.0` en `game_over`.
  - `survival_v3`: potencial de completitud horizontal `4.0 * sum((cells_r / 10)²)` al fijar pieza + `+0.2` lock bonus, `-0.3 * Δholes`, `-0.03 * Δbumpiness` (sin `Δagg_height`, sin `d_score`, sin penalty/frame), `+10.0 * d_lines²` y `-5.0` en `game_over`.
  - `survival_v4`: ajuste sobre `v3` tras observar exceso de huecos tapados (`holes=54` en Exp. 7): baja `row_potential` a `2.0`, sube penalización de `Δholes` a `-0.5`, sube `lock_bonus` a `+0.3`, `Δbumpiness` `-0.05`, y líneas `+15.0 * d_lines²`.
  - `survival_v5`: ablación de 1 sola variable sobre `v3`: sube `Δholes` de `-0.3` a `-0.4` manteniendo intactos `row_potential=4.0`, `lock_bonus=0.2`, `Δbumpiness=-0.03`, `line_weight=10.0` y `game_over=-5.0`.
  - `custom`: invoca `TetrisGymEnv._get_custom_reward()` (hook dummy retornando `0.0` para prototipos rápidos antes de versionarlos como `*_vN`).

## Tracking de corridas (`JSONL`)

- `ExperimentResults.save_jsonl(path, phase="train", metadata=...)` en `rl/experiment.py` guarda cada corrida en `runs/<exp>-<timestamp>-<phase>.jsonl` (ignorado en `.gitignore`).
- Formato:
  - Primera línea (`"type": "meta"`): experimento, fase, timestamp UTC, `total_episodes` y metadata (nivel, `reward_mode`, `seed`, `device`, `mean_loss`, `num_updates`, `buffer_size`).
  - Una línea por episodio (`"type": "episode"`): `episode`, `last_reward`, `total_reward`, `length`, `elapsed_time`, `score`, `lines`, `solved`.

## Experimento 1 — Baseline `DeepQAgent` (`lines_height`, nivel 18)

**Fecha:** 2026-12-20
**Script:** `main.py` (`seed=42`)
**Dispositivo:** `cpu` *(MPS no disponible dentro del sandbox de ejecución)*

### Configuración del agente (`rl/agents/deep_q_agent.py`)

- Arquitectura: CNN Nature DQN sobre frame en escala de grises `84x84` (`uint8` en replay buffer, normalizado a `[0, 1]` en GPU/CPU).
  - `Conv2d(1→32, 8x8, stride 4)` → `Conv2d(32→64, 4x4, stride 2)` → `Conv2d(64→64, 3x3, stride 1)` → `Linear(3136→512)` → `Linear(512→n_actions)`.
- Técnicas incluidas:
  - Experience Replay (`buffer_size=50_000`, `batch_size=32`, `min_buffer_size=500`).
  - Target Network (sincronización dura cada `target_update_freq=500` updates).
  - Double DQN (`double_dqn=True`).
  - Huber loss (`SmoothL1Loss`) + gradient clipping (`max_grad_norm=10.0`).
  - Optimizador Adam (`lr=1e-4`), `gamma=0.99`, `train_every=4`.
  - Exploración ε-greedy con decaimiento `(1 - episode / total_episodes) ** 0.5`.

### Parámetros de corrida

- `reward_mode`: `lines_height`
- `level`: `18`
- `train`: `10` episodios, `max_steps=1000`
- `test`: `2` episodios, `max_steps=1000`, greedy (`exploration_factor=0`)

### Resultados de entrenamiento

| Episodio | Return | Pasos | Score | Lines |
| ---: | ---: | ---: | ---: | ---: |
| 0 | -20.00 | 936 | 0 | 0 |
| 1 | -20.00 | 788 | 0 | 0 |
| 2 | -20.00 | 853 | 0 | 0 |
| 3 | -19.00 | 526 | 0 | 0 |
| 4 | -20.00 | 602 | 0 | 0 |
| 5 | -20.00 | 733 | 0 | 0 |
| 6 | -20.00 | 932 | 0 | 0 |
| 7 | -20.00 | 727 | 2 | 0 |
| 8 | -20.00 | 994 | 0 | 0 |
| 9 | -17.00 | 1000 | 2 | 0 |

- **Retorno promedio (train):** `-19.6`
- **Pasos promedio (train):** `809.1`
- **Tiempo promedio (train):** `4.19s / episodio` (~`193 steps/s` en CPU)
- **Updates realizados:** `1898`
- **Tamaño final del buffer:** `8091`
- **Loss promedio (Huber):** `0.0181`

### Resultados de evaluación (greedy)

- **Retorno promedio (test):** `-19.0`
- **Pasos promedio (test):** `443.0`
- **Tiempo promedio (test):** `0.68s / episodio`

### Observaciones

- El pipeline completo ya funciona de extremo a extremo con reward real, terminal masking (`done`), métricas de `score` y `lines`, y updates estables (loss `0.0181`).
- En `lines_height` con `0` líneas completadas, el retorno satura cerca de `-20` (la altura máxima del tablero). Por eso es difícil distinguir supervivencia útil de game over rápido.
- 10 episodios / `8091` pasos son insuficientes para que una CNN sin frame-stacking ni entrenamiento largo aprenda a completar líneas en nivel 18.
- Los `Score: 2` en episodios 7 y 9 vienen de soft-drop, no de líneas.

### Comparación `cpu` vs `mps` (misma configuración, `seed=42`)

| Dispositivo | Train avg (s/ep) | Pasos avg (train) | Throughput train | Test avg (s/ep) | Throughput test | Updates | Mean loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu` *(sandbox)* | 4.19s | 809.1 | ~193 steps/s | 0.68s | ~652 steps/s | 1898 | 0.0181 |
| `mps` *(fuera de sandbox)* | 4.45s | 758.1 | ~171 steps/s | 1.20s | ~333 steps/s | 1771 | 0.0179 |

- **Conclusión:** a esta escala (`batch_size=32`, 1 entorno, inferencia `batch=1`), **`mps` es ~12% más lento en train y ~49% más lento en test** que `cpu` por el overhead de transferencia CPU ↔ MPS en cada paso. `mps` solo convendría al aumentar `batch_size`, usar entornos vectorizados o una red más grande.

### Próximos experimentos candidatos

1. Correr fuera del sandbox para usar `mps` y medir la aceleración frente a CPU (`~193 steps/s`).
2. Agregar **frame stacking** (4 frames) y **frame skipping** (repetir acción 2–4 frames) para que la red observe movimiento y la pieza actual con menos ruido.
3. Recortar el ROI del tablero antes de redimensionar a `84x84` (hoy se comprime toda la pantalla NES `240x256`).
4. Comparar `reward_mode`: `lines_height` vs `score_height` vs `all` (y evaluar penalización por game over / recompensa por sobrevivir o por drop).
5. Probar nivel más bajo (`level=0` o `level=9`) antes de subir a `level=18`.
6. Agregar opción de **prioritized experience replay** o **dueling DQN** y comparar contra este baseline.
7. **RL asíncrono / vectorizado (pospuesto):** no cablear `AsyncVectorEnv` todavía; el cuello de botella actual es la señal de reward y la representación, no la velocidad (`~193 steps/s` en CPU). Revisitar cuando el agente complete líneas en 1 entorno, evaluando `VectorNESEmulator` de `nes-py 9.0.1` (sin overhead IPC de procesos Python) frente a `gymnasium.vector.AsyncVectorEnv`.

## Experimento 2 — `DeepQAgent` escalado + reward `survival_v1` (nivel 9, `mps`)

**Fecha:** 2026-12-20
**Script:** `main.py` (`seed=42`)
**Dispositivo:** `mps` *(fuera del sandbox)*
**Estado:** finalizado (`21m31s`; lanzado con etiqueta `custom` antes de versionar el nombre como `survival_v1`, con la misma fórmula exacta).

### Diseño del reward `survival_v1` (`TetrisGymEnv._get_reward_survival_v1`)

- Objetivo: evitar el *stalling* (retrasar caída en `level=0`) y guiar hacia tablero plano sin huecos y limpieza de líneas.
- Fórmula por paso usando deltas del tablero `20×10` en RAM (`_board_metrics`):
  - `-0.001` por paso (presión de tiempo leve).
  - `+5.0 * d_lines²` al completar líneas (`1 → +5`, `2 → +20`, `3 → +45`, `4 → +80`).
  - `+min(0.01 * d_score, 1.0)` señal mínima de soft-drop sin eclipsar líneas.
  - `-0.05 * Δagg_height`, `-0.5 * Δholes`, `-0.1 * Δbumpiness` (al bajar altura o eliminar huecos, el delta negativo suma recompensa positiva).
  - `-5.0` en `game_over`.

### Parámetros de corrida

- `reward_mode`: `survival_v1` *(en el JSONL de esta corrida aparecerá como `custom`)*
- `level`: `9`
- `train`: `100` episodios, `max_steps=2000`
- `test`: `5` episodios, `max_steps=2000`, greedy (`exploration_factor=0`)
- `batch_size`: `128`, `buffer_size`: `100_000`, `min_buffer_size`: `2_000`, `target_update_freq`: `2_000`, `train_every`: `4`, `double_dqn`: `True`

### Resultados

- **Logs:** `runs/Tetris-DQN-custom-lvl9-20261220T054707Z-{train,test}.jsonl`
- **Entrenamiento (100 episodios, `154,974` pasos):**
  - Retorno promedio: **`-46.39`** (min `-62.98`, max `-27.40`)
  - Pasos promedio: **`1549.7`** (`max_steps=2000` alcanzado solo en `5/100` episodios)
  - Tiempo promedio: **`12.65s / ep`** (**`~122 steps/s`** en `mps` sin las optimizaciones post-Exp 2)
  - Líneas totales: **`2`** (`ep 20`: `1` línea, `score=400`, `ret=-33.66`; `ep 88`: `1` línea, `score=400`, `ret=-32.72`)
  - Updates: `38,244`, buffer: `100,000`, `mean_loss`: `0.0224`

| Bloque | Retorno avg | Pasos avg | Líneas | Tiempo avg/ep |
| --- | ---: | ---: | ---: | ---: |
| `00-19` | -46.95 | 1595.0 | 0 | 11.2s |
| `20-39` | -45.62 | 1431.5 | 1 | 11.2s |
| `40-59` | -48.21 | 1690.2 | 0 | 13.8s |
| `60-79` | -44.84 | 1619.1 | 0 | 14.1s |
| `80-99` | -46.30 | 1412.9 | 1 | 12.9s |

- **Evaluación greedy (5 episodios):**
  - Retorno promedio: **`-39.80`** (min `-51.55`, max `-33.36`)
  - Pasos promedio: **`1212.2`** (`4.07s / ep`, **`~298 steps/s`**)
  - Líneas: **`0`** (`score`: `1–6` por soft-drop)

### Observaciones

- `survival_v1` **elimina el *stalling*** (`max_steps` solo 5/100) y rompe la meseta de `-20` de `lines_height`, dando un rango de señal claro (`-62.98` a `-27.40`).
- La curva de retorno por bloque de 20 eps quedó prácticamente plana (`-46.95` → `-46.30`), confirmando que **1 solo frame `84×84` sin ROI, sin `NEXT` ni `frame_stack`** limita severamente el aprendizaje.
- El tiempo por episodio subió de `11.2s` (eps `00-39`) a `14.1s` (eps `60-79`) al bajar `eps` y aumentar las llamadas `pick_action` (`batch=1`) en `mps`.
- En `test` greedy el retorno promedio (`-39.80`) superó al de `train` (`-46.39`), señal de que el agente sí evitó errores extremos (menos huecos/altura) aunque aún no limpia líneas de forma consistente.

## Roadmap de representación y arquitectura (acordado)

- **Observación (solo píxeles, apto para juego en vivo/competitivo):**
  - **Frame stacking (`frame_stack=4`)** en `ReplayBuffer` circular preasignado: almacena **1 frame `(84, 84)` `uint8` por transición** (~`705 MB` para `100_000` pasos, frente a `~5.6 GB` si se guardaran `state_stack` + `next_state_stack` duplicados) y arma los stacks al muestrear sin cruzar límites de episodio.
  - **ROI crop (`use_roi=True`, `include_next_piece=True`):** tablero `obs[48:208, 96:176]` (`160×80`, `20×10` tiles de `8×8` px) redimensionado a `(84, 60)` + caja `NEXT` `obs[112:144, 192:224]` (`32×32`) redimensionada a `(24, 24)` en un lienzo `(84, 84)`.
  - **Uso de RAM solo en entrenamiento:** `self._board` / `_board_metrics` se usan únicamente para el **reward shaping** (`survival_v1`). En inferencia en vivo el agente solo necesita el recorte de video.
- **Arquitectura de red:**
  1. Siguiente iteración: **Dueling DQN** (`DuelingQNetwork`, flag `dueling=True` ya implementado en `DeepQAgent`) — separa `V(s)` y `A(s, a)` sobre la misma CNN.
  2. Después: **IMPALA CNN** (bloques residuales) para mayor capacidad espacial.
  3. Luego: **PPO + entornos vectorizados** (`VectorNESEmulator` o `AsyncVectorEnv`).

## Optimizaciones de performance (post-Experimento 2)

Aplicadas sobre el código base (no activas en `task-25`, que ya corría con la versión anterior en memoria):

- **Preprocesamiento CPU (`rl/agents/deep_q_agent.py`):**
  - Recorte de `BOARD_ROI` (`160×80`) y `NEXT_PIECE_ROI` (`32×32`) **antes** de convertir a escala de grises (`13,824` px frente a `61,440`, **~4.4× menos píxeles**).
  - Conversión a gris en enteros *fixed-point* (`uint16`) + *resize nearest-neighbor* en NumPy con tablas de índices cacheadas (`_RESIZE_INDEX_CACHE`), sin crear tensores PyTorch ni llamar `F.interpolate`.
  - Medido: **`0.055 ms / frame`** (~18,000 frames/s en CPU).
- **Caché de frame entre `pick_action` y `update_policy` (`rl/agents/deep_q_agent.py`):**
  - Reutiliza `self._last_frame` si `old_state is self._last_state_ref`, reduciendo el preprocesamiento de **2 llamadas/paso a 1**.
- **`ReplayBuffer.sample()` vectorizado (`rl/agents/deep_q_agent.py`):**
  - `_gather_stacks()` arma `states` y `next_states` `(B, 4, 84, 84)` con *fancy indexing* y máscara booleana en NumPy respetando límites de episodio y *wrap-around*.
  - Medido: **`1.52 ms / call`** para `batch_size=128` (`5000` frames en buffer).
- **Caché de tablero en `survival_v1` (`rl/environments/tetris.py`):**
  - Evita recalcular `_board_metrics(board)` cuando `self._board` no cambió respecto al paso previo (`np.array_equal`).
- **`FrameSkip` (`rl/environments/tetris.py`, `main.py`):**
  - Wrapper Gymnasium que repite la acción `skip` frames (`FRAME_SKIP = 4` en `main.py`, default `1` en `make_env`), reduciendo decisiones de red y llamadas a `pick_action`.
  - **Restricción:** no usar `frame_skip=4` (o bajarlo a `1`–`2`) al subir a niveles rápidos (`level >= 18/19`), donde la gravedad impide corregir a tiempo si se repite la misma acción varios frames.
- **Menor overhead por paso/update (`rl/agents/deep_q_agent.py`):**
  - `_online_stack` preasignado `(1, frame_stack, 84, 84)` en lugar de `deque` + `np.stack` en cada `pick_action`.
  - `optimizer.zero_grad(set_to_none=True)` en `_optimize_step()`.
  - Transferencia de frames en `uint8` al dispositivo (`_to_tensor` convierte y divide `/ 255.0` en GPU/CPU), ahorrando **`4×` ancho de banda** frente a `float32`.
  - `DuelingQNetwork` disponible vía `arch="dueling"` / `dueling=True` y `ImpalaQNetwork` vía `arch="impala"` en `DeepQAgent`.
- **Correcciones y utilidades pre-Experimento 3:**
  - `Agent.reset_episode()` al inicio de `solve_episode()` (antes `test()` no limpiaba `_online_stack` y mezclaba los primeros 3 frames entre episodios de evaluación) y separación `dones` (`terminated`) vs. `episode_ends` (`terminated or truncated`) en `ReplayBuffer`.
  - `torch.manual_seed(seed)` en `Experiment._reset_seeds`.
  - `FrameSkip` copia solo el frame final (`copy_screen=False` dentro de `TetrisA-v4`).
  - Schedule ε-greedy cambiado de cóncavo `(1 - ep/N)**0.5` (que mantenía `eps > 0.50` durante el **75%** del entrenamiento y no bajaba de `0.14` hasta el episodio `98/100`) a **lineal con piso** (`1.0 → 0.05` en el primer `70%`).
  - Verificación de ROIs en frame real (`current_piece=Ih`, `next_piece=Sh`): `BOARD_ROI=(48, 208, 96, 176)` exacto (`y=0..6, x=24..54` tras recorte), `NEXT_PIECE_ROI=(112, 144, 192, 224)` centrado (`y=8..22, x=4..26`).
  - Checkpointing `save()`/`load()` en `DeepQAgent`: `best.pt` solo `online_net` (`include_optimizer=False`, `~4.5–13 MB`), `final.pt` completo (`~18–53 MB`).

### Benchmark `cpu` vs `mps` con configuración nueva (`frame_stack=4`, ROI + `NEXT`, `frame_skip=2`, `batch_size=128`, `train_every=4`, `eps=0.1`)

| Arquitectura | `cpu` | `mps` | Aceleración |
| --- | ---: | ---: | ---: |
| `impala` | `5.5 steps/s` (72.88s / 400) | **`25.9 steps/s`** (15.47s / 400) | **`4.7×` a favor de `mps`** |
| `dueling` | `47.6 steps/s` (8.41s / 400) | **`75.4 steps/s`** (5.30s / 400) | **`1.6×` a favor de `mps`** |

- A diferencia del baseline (`batch_size=32`, 1 frame), con `frame_stack=4` y `batch_size=128` **`mps` supera ampliamente a `cpu`** en ambas arquitecturas.

## Experimento 3 — `IMPALA` + `survival_v1` + `frame_stack=4` + ROI/NEXT (`level=9`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-DQN-impala-survival_v1-lvl9-skip2-20261220T061502Z-{train,test}.jsonl`
**Checkpoints:** `runs/Tetris-DQN-impala-survival_v1-lvl9-skip2-20261220T061502Z-{best,final}.pt`
**Config:** `arch=impala`, `frame_skip=2`, `frame_stack=4`, `use_roi=True`, `include_next_piece=True`, `batch_size=128`, `buffer_size=100_000`, `min_buffer_size=2_000`, `target_update_freq=2_000`, `train_every=4`, `eps: 1.0 → 0.05` (lineal `70%`), `120` eps, `max_steps=1500`, `seed=42`.

- **Train (`120` eps, `73,813` pasos, `22.91s / ep`, `~26 steps/s`):**
  - Retorno promedio: **`-41.62`** (min `-61.02`, max `-21.12`)
  - Pasos promedio: **`615.1`** (`715.2` en eps `000-023` → **`546.2`** en eps `096-119`)
  - Score promedio: **`2.48`** (`0.4` → `4.3`), líneas totales: **`0`**
  - Updates: `17,954`, buffer: `73,813`, `mean_loss`: `0.0285`
- **Test greedy (`5` eps):**
  - Retorno promedio: **`-35.83`** (mejor que Exp. 2 `-39.80` y Exp. 4 `-39.37`)
  - Pasos promedio: **`501.6`**, `score=0`, `lines=0`

| Bloque | Retorno avg | Pasos avg | Score avg | Líneas |
| --- | ---: | ---: | ---: | ---: |
| `000-023` | -42.14 | 715.2 | 0.4 | 0 |
| `024-047` | -42.86 | 664.5 | 1.1 | 0 |
| `048-071` | -42.57 | 593.3 | 3.1 | 0 |
| `072-095` | -38.50 | 556.3 | 4.3 | 0 |
| `096-119` | -42.04 | 546.2 | 3.5 | 0 |

## Experimento 4 — `Dueling DQN` + `survival_v1` + `frame_stack=4` + ROI/NEXT (`level=9`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-DQN-dueling-survival_v1-lvl9-skip2-20261220T070110Z-{train,test}.jsonl`
**Checkpoints:** `runs/Tetris-DQN-dueling-survival_v1-lvl9-skip2-20261220T070110Z-{best,final}.pt`
**Config:** idéntica a Exp. 3 salvo `arch=dueling`, `200` eps.

- **Train (`200` eps, `125,719` pasos, `7.55s / ep`, `~77 steps/s`):**
  - Retorno promedio: **`-43.43`** (min `-61.91`, max `-22.27`)
  - Pasos promedio: **`628.6`** (`706.3` en eps `000-039` → **`517.1`** en eps `160-199`)
  - Score promedio: **`3.73`**, líneas totales: **`1`** (`ep 14`, `score=400`, `ret=-41.63`, `steps=963`)
  - Updates: `30,930`, buffer: `100,000`, `mean_loss`: `0.0305`
- **Test greedy (`5` eps):**
  - Retorno promedio: **`-39.37`** (`min -46.96`, `max -26.42`)
  - Pasos promedio: **`389.0`**, **`score avg=11.4`** (`5–21` soft-drop), `lines=0`

| Bloque | Retorno avg | Pasos avg | Score avg | Líneas |
| --- | ---: | ---: | ---: | ---: |
| `000-039` | -44.31 | 706.3 | 10.4 | 1 |
| `040-079` | -43.67 | 691.2 | 0.6 | 0 |
| `080-119` | -43.18 | 682.3 | 1.1 | 0 |
| `120-159` | -41.71 | 546.1 | 3.0 | 0 |
| `160-199` | -44.31 | 517.1 | 3.5 | 0 |

### Diagnóstico crítico (Exp. 3 y Exp. 4): *reward hacking* hacia suicidio rápido

- En **ambas** arquitecturas el agente **redujo la duración del episodio** al bajar `eps`:
  - `IMPALA`: `715 → 546` pasos en train (`501.6` en test).
  - `Dueling`: `706 → 517` pasos en train (**`389.0` en test**, con `score=11.4` por soft-drop y `ep 2` alcanzando `ret=-26.42` en solo `360` pasos).
- **Causa raíz en `survival_v1`:** casi todas las transiciones sin líneas daban retorno **neto negativo** (`-0.001`/frame + `Δagg_height`/`Δholes`/`Δbumpiness` al fijar pieza). Al no conocer aún cómo hacer líneas, la forma óptima de maximizar el retorno con `survival_v1` fue **hacer soft-drop y morir rápido con una columna limpia** (pagar `-5.0` pronto y evitar acumular `-0.001` y altura durante `700+` pasos).
- **Decisión:** no seguir escalando `survival_v1`; crear **`survival_v2`** para invertir ese incentivo antes de correr Exp. 5 y Exp. 6.

## Experimento 5 — `Dueling DQN` + `survival_v2` (`level=9`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-DQN-dueling-survival_v2-lvl9-skip2-20261220T072749Z-{train,test}.jsonl`
**Checkpoints:** `runs/Tetris-DQN-dueling-survival_v2-lvl9-skip2-20261220T072749Z-{best,final}.pt`
**Config:** `arch=dueling`, `reward_mode=survival_v2`, `frame_skip=2`, `frame_stack=4`, `use_roi=True`, `include_next_piece=True`, `batch_size=128`, `buffer_size=100_000`, `min_buffer_size=2_000`, `target_update_freq=2_000`, `train_every=4`, `eps: 1.0 → 0.05` (`70%`), `200` eps, `max_steps=1500`, `seed=42`.

- **Train (`200` eps, `7.14s / ep`, `~77 steps/s`):**
  - Retorno promedio: **`-38.69`** (min `-59.90`, max `-21.45`), pasos avg: **`597.9`**, score avg: `2.69`, líneas totales: **`0`**
  - Updates: `29,396`, buffer: `100,000`, `mean_loss`: `0.0339`
- **Test greedy (`5` eps):**
  - Retorno promedio: **`-36.64`** (min `-44.45`, max `-31.95`), pasos avg: **`369.6`**, score avg: `4.4`, líneas: **`0`**

## Experimento 6 — `IMPALA` + `survival_v2` + `train_every=8` (`level=9`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-DQN-impala-survival_v2-lvl9-skip2-20261220T075152Z-{train,test}.jsonl`
**Checkpoints:** `runs/Tetris-DQN-impala-survival_v2-lvl9-skip2-20261220T075152Z-{best,final}.pt`
**Config:** idéntica a Exp. 5 salvo `arch=impala`, `train_every=8`, `150` eps.

- **Train (`150` eps, `12.35s / ep`, `~45 steps/s` — `1.7×` más rápido que `train_every=4`):**
  - Retorno promedio: **`-38.02`** (min `-54.75`, max `-20.55`), pasos avg: **`595.1`**, score avg: `2.33`, líneas totales: **`0`**
  - Updates: `10,908`, buffer: `89,261`, `mean_loss`: `0.0380`
- **Test greedy (`5` eps):**
  - Retorno promedio: **`-29.27`** (mejor test de la serie; `ep 4`: **`-18.35`** en `457` pasos), pasos avg: **`455.4`**, score avg: `0.2`, líneas: **`0`**

## Resumen comparativo (Exp. 1 – 22b)

| Exp | Arquitectura | Reward | `skip` | `train_every` | Eps | Duración | Train ret avg | Test ret avg (greedy) | Pasos test avg | Líneas (train/test) | Throughput |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Nature` (1 frame) | `lines_height` | 1 | 4 | 10 | `~0.8m` | `-19.60` | `-19.00` | `443.0` | `0 / 0` | `~193 steps/s` *(cpu)* |
| 2 | `Nature` (1 frame) | `survival_v1` | 1 | 4 | 100 | `21.5m` | `-46.39` | `-39.80` | `1212.2` | `2 / 0` | `~122 steps/s` *(mps)* |
| 3 | `IMPALA` (`stack=4`, ROI) | `survival_v1` | 2 | 4 | 120 | `~46.0m` | `-41.62` | `-35.83` | `501.6` | `0 / 0` | `~26 steps/s` *(mps)* |
| 4 | `Dueling` (`stack=4`, ROI) | `survival_v1` | 2 | 4 | 200 | `~25.4m` | `-43.43` | `-39.37` | `389.0` | `1 / 0` | `~77 steps/s` *(mps)* |
| 5 | `Dueling` (`stack=4`, ROI) | `survival_v2` | 2 | 4 | 200 | `~24.1m` | `-38.69` | `-36.64` | `369.6` | `0 / 0` | `~77 steps/s` *(mps)* |
| 6 | `IMPALA` (`stack=4`, ROI) | `survival_v2` | 2 | 8 | 150 | `~31.2m` | `-38.02` | `-29.27` | `455.4` | `0 / 0` | `~45 steps/s` *(mps)* |
| 7 | `Nature` (`stack=4`, ROI) | `survival_v3` | 2 | 4 | 120 | `14.7m` | `-8.35` | `-12.28` | `488.2` | `1 / 0` | `~93 steps/s` *(mps)* |
| 8 | `Nature` (`stack=4`, ROI, `e=8`) | `survival_v3` | 2 | 4 | 240 | `20.7m` | `-9.85` | `-13.80` *(audit)* | `407.8` | `0 / 0` | `~112 steps/s` *(mps)* |
| 9 | **`PPO Nature`** (`stack=4`, ROI, `e=8`) | `survival_v3` | 2 | `128×8` | 179 | **`4.2m`** | `-8.82` | `-14.64` | `613.4` | **`2 / 0`** | **`~523 steps/s`** *(mps)* |
| 10 | **`PPO Nature`** (`stack=4`, ROI, `e=8`) | `survival_v4` | 2 | `128×8` | 172 | **`4.1m`** | `-24.12` | `-18.89` | `443.0` | `1 / 0` | **`~529 steps/s`** *(mps)* |
| 11 | **`PPO Nature`** (`stack=4`, ROI, `tap`, `e=8`) | `survival_v3` | 2 | `128×8` | 611 | **`17.2m`** | **`-3.78`** | **`-1.82`** *(stoch `+1.30`)* | `786.4` | **`14 / 0`** | **`~517 steps/s`** *(mps)* |
| 12 | **`PPO Nature`** (`stack=4`, ROI, `tap`, `e=8`) | `survival_v5` | 2 | `128×8` | 326 | `9.0m` | `-13.23` | `-12.10` *(stoch `-13.89`)* | `943.4` | `6 / 0` | `~510 steps/s` *(mps)* |
| 13 | **`PPO IMPALA`** (`stack=4`, ROI, `tap`, `e=8`) | `survival_v3` | 2 | `128×8` | 294 | `19.7m` | `-5.58` | `-4.18` *(stoch `-6.44`)* | `829.6` | `4 / 0` | `~227 steps/s` *(mps)* |
| 14 | **`Afterstate CNN`** (`20×10`, BFS *tucks*, `next`) | `+0.1/pc + lines²` | — | `1` *(off-policy)* | 400 | **`12.1m`** | `-0.53` *(últ. 40)* | **`+1.44`** | **`38.4 pcs`** | **`265 / 11 (avg 2.2, max 4)`** | `~15.6 pcs/s` *(mps)* |
| 15 | **`Afterstate CNN`** (`20×10`, `--sim`, BFS, `next`) | `+0.1/pc + lines²` | — | `2` *(off-policy)* | 1500 | `13.4m` | `+3.14` *(pico `ep 1200`)* | `+1.23` *(NES real)* | `37.3 pcs` | `3449 / 21 (avg 2.1, max 3)` | **`~65.0 pcs/s`** *(mps)* |
| 16 | **`Afterstate ResNet-KataGo`** (`20×10`, `--sim`, BFS, `next`, Polyak) | `nes` (`2/5/15/60`, `+0.01/pc`) | — | `2` *(off-policy)* | 1000 | `52.1m` | **`+5.75`** *(pico `ep 401`)* | **`+4.25` 1-ply / `+17.72` 2-ply** *(`best.pt`, NES real)* | **`45.5 / 61.6 pcs`** | **`2849 / 109 (2-ply avg 10.9, max 21)`** | `~12.8 pcs/s` *(mps)* |
| 17 | `Afterstate ResNet` (`TD(n)` ablation `n=1,3,5`) | `nes` (`lw=2.0`, `b=10`) | — | `4` *(off-policy)* | `300×3` | `21.2m` | `n=1` domina (`+5.86` vs `+2.08` / `-0.86`) | `eval Sim`: `n=1` **`5.15`** vs `3.05` / `1.90` | — | `max=11` (`n=1`) | — |
| 18 | `Afterstate ResNet-KataGo` (`c=64`, `TD(0)`, `lw=2.0`, `b=10`) | `nes` (`lw=2.0`, `b=10`) | — | `4` *(off-policy)* | 1500 | `43.1m` | `+7.48` *(pico `ep 700`)* | `+6.47` 1-ply / `+25.76` 2-ply *(`best.pt`, NES)* | `46.6 / 69.2 pcs` | `4374 / 5.40` (1-ply) · `14.27` (2-ply `k=16`) | `~23.8 pcs/s` *(mps)* |
| 19 | **`AfterstatePPO ResNet`** (`lvl 9`, `smooth_l1`) | `nes` (`lw=2.0`, `b=10`) | — | `1024×2` | `41k` pcs | `25.4m` | `+3.47` *(upd 40)* | **`+31.00` 1-ply / `+117.09` 2-ply** *(NES)* | `79.5 / 168.9 pcs` | `16.07` (1-ply) · **`57.60`** (2-ply) | `~27.0 pcs/s` *(mps)* |
| 20 | **`AfterstatePPO ResNet`** (`--resume` → `123k` pcs, `lvl 9`) | `nes` (`lw=2.0`, `b=10`) | — | `1024×2` | `123k` pcs | `50.9m` | `+55.27` *(upd 70)* | **`+341.24` 1-ply / `+458.13` 2-ply** *(NES, post-fix)* | `244.3 / 500.0 pcs` | `82.67` (`4L=36`) · **`196.07`** (`15/15` trunc.) | `~27.4 pcs/s` *(mps)* |
| 21 | **`AfterstatePPO ResNet`** (`lvl 18`, `HL-Gauss 61`, `max=1000`) | `nes` (`lw=2.0`) | — | `1024×2` | `82k` pcs | `48.8m` | `+102.17` *(upd 80)* | `+269.37` 1-ply / **`+887.80`** 2-ply *(NES)* | `230.5 / 1000.0 pcs` | `78.07` (`4L=24`) · **`398.0`** (`5/5 lvl 45`) | `~29.5 pcs/s` *(mps)* |
| 22 | **`AfterstatePPO ResNet`** (`lvl 18`, `nes_score`, `HL-Gauss 101`) | `nes_score` (`lw=1.0`) | — | `1024×2` | `82k` pcs | `46.7m` | `eval 62k` *(upd 80)* | `72k` (`tr=8.1%`) 1-ply / `185k` (`tr=0%`) 2-ply *(NES)* | `170.6 / 516.4 pcs` | `54.30` (`4L=11`) · `193.0` (`4L=0`) | `~29.6 pcs/s` *(mps)* |
| 22b | `2-ply` Gumbel root prior (`Exp. 22`, `3` eps `Sim`, `max=350`) | `nes_score` | — | *(inferencia)* | — | `3.8m` | — | **`pw=1.0`: `144.5k`** (`tr=7.5%`, `pts/L=1,351`) vs `pw=0`: `122.5k` (`tr=1.0%`) | `300.0 / 350.0 pcs` | `107.0` (`4L=6`) vs `132.7` (`4L=1`) | — |

### Conclusiones de la tanda nocturna

1. **`IMPALA` ganó consistentemente** frente a `Dueling` y `Nature` en retorno de `test` greedy en ambos rewards (`-35.83` vs `-39.37` en `v1`; **`-29.27` vs `-36.64`** en `v2`).
2. **`train_every=8` en `IMPALA` aceleró `1.7×` (`26 → 45 steps/s`)** sin degradar (de hecho mejoró) el resultado de evaluación.
3. **Por qué aún no se estabilizan líneas (`3` líneas en `~780` episodios totales):**
   - Aunque `survival_v2` eliminó el `-0.001`/frame y el `d_score`, la suma de penalizaciones de tablero (`-0.5 * Δholes`, `-0.05 * Δagg_height`, `-0.05 * Δbumpiness`) sigue superando al `+0.5` por pieza fijada (`ret ≈ -28` de tablero + `-10` de `game_over` = `-38`). Por eso apilar una columna limpia sin huecos y morir en `~450` pasos sigue dando mejor retorno (`-18.35`) que jugar más tiempo (`-38`).
   - **Decisión:** no lanzar más corridas nocturnas idénticas ("lanzar por lanzar"). El siguiente salto requiere cambiar **estructura del problema**, no solo tiempo de entrenamiento:
     1. **Reward de completitud de fila / positivo por pieza (`survival_v3`):** premiar `max(sum(row)/10)²` o un bono por pieza fijada > penalización media para que sobrevivir y llenar filas sea estrictamente mejor que apilar verticalmente.
     2. **PPO + entornos vectorizados (`VectorNESEmulator` / `AsyncVectorEnv`):** multiplicar throughput `8×–16×` para descubrir líneas en minutos.
     3. **Macro-acciones / *curriculum* en `level=0`:** reducir el crédito temporal de `~60` decisiones/pieza.

### Auditoría visual y de acciones (checkpoints `final.pt`, seeds `100–104`, evaluados bajo `survival_v2`)

| Modelo | `ret` | `steps` | `locks` | `holes` | `bump` | `max_row` | Acciones dominantes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Exp3 IMPALA v1` | `-31.40` | `473.4` | `10.8` | `41.2` | `39.6` | `4.0` | `NOOP 65%`, `B 19%` |
| `Exp4 Dueling v1` | `-36.81` | `428.4` | `14.0` | `53.8` | `28.4` | `5.6` | `down 37%`, `right 23%` |
| `Exp5 Dueling v2` | `-37.73` | `480.6` | **`15.0`** | `55.6` | `33.2` | **`6.6`** | `down 36%`, `left 18%`, `right 14%` |
| `Exp6 IMPALA v2` | `-28.57` | `490.2` | `11.2` | `36.2` | `40.6` | `4.4` | `B 63%`, `NOOP 24%` |

- **Hallazgo:** **`IMPALA` no ganó por jugar mejor Tetris**, sino por explotar el *reward hack* más agresivamente: spameó `NOOP`/`B` (`84–87%`) dejando caer piezas en una columna vertical central (`11` locks, `max_row=4.0–4.4`).
- `Exp5 Dueling v2` sí repartió piezas horizontalmente (`left+right=32%`, hasta `20` locks / `max_row=7`), pero `survival_v2` lo castigó peor (`-28.50` vs `-20.50` del pilar).
- **Verificación de `survival_v3` sobre esos mismos episodios:**
  - `Exp5 Dueling v2 (spread, seed=102)`: **`+0.76`** (`row_pot*4 = +15.20`)
  - `Exp6 IMPALA v2 (pillar, seed=103)`: **`-5.12`** (`row_pot*4 = +5.28`)
- **Artefactos visuales generados:** `assets/checkpoints_comparison.png` (comparación de tableros de `IMPALA` pilar vs `Dueling` abierto).

## Experimento 7 — `Nature` + `survival_v3` (prueba corta de señal, `level=9`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-DQN-nature-survival_v3-lvl9-skip2-20261220T153949Z-{train,test}.jsonl`
**Checkpoints:** `runs/Tetris-DQN-nature-survival_v3-lvl9-skip2-20261220T153949Z-{best,final}.pt`
**Duración:** `14.73m` (`873.5s` train + `10.0s` test)

- **Train (`120` eps, `80,946` pasos, `7.27s / ep`, `~86–99 steps/s`):**
  - Retorno promedio: **`-8.35`**, pasos avg: **`674.6`**, **`lines=1`** (`ep 79`: `score=401`, **`ret=+10.27`**, `steps=1014`).
  - Por bloque (24 eps): `000-023: -8.14`, `024-047: -8.91`, `048-071: -6.68`, `072-095: -8.28` (`1` línea), `096-119: -9.75`.
  - Updates: `19,737`, buffer: `80,946`, `mean_loss`: `0.0141`.
- **Auditoría `final.pt` / `best.pt` (seeds `100–104`, bajo `survival_v3`):**
  - `final.pt`: `ret=-10.45`, `steps=601.6`, `locks=14.8`, `holes=54.2`, `bump=31.0`, `max_row=6.2`. Acciones: **`NOOP 21%, A 14%, B 27%, right 12%, left 11%, down 15%`**.
  - `best.pt` (`ep 79`): `ret=-9.74`, `steps=646.6`, `locks=14.8`, `holes=52.6`, `bump=29.6`, `max_row=6.0`. Acciones: **`NOOP 19%, A 22%, B 19%, right 12%, left 16%, down 12%`**.
- **Lectura clave:** **`survival_v3` rompió completamente el colapso a pilar `NOOP`/`B` de `IMPALA v1/v2`** — la política usa las 6 acciones de forma equilibrada y reparte piezas a lo ancho (`max_row=6.0–6.2`, `locks=14.8`), aunque todavía faltan más muestras/pasos para limpiar líneas de forma consistente.

## Experimento 8 — DQN vectorizado (`num_envs=8`, `Nature`, `survival_v3`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-DQN-nature-survival_v3-lvl9-skip2-20261220T155525Z-train.jsonl`
**Checkpoints:** `runs/Tetris-DQN-nature-survival_v3-lvl9-skip2-20261220T155525Z-{best,final}.pt`
**Duración:** `20.65m` (`1239.2s` train; `test()` falló por un bug de 1 línea en `pick_action` usando `_online_stack` completo en vez de `_online_stack[:1]`, ya corregido).

- **Train (`240` eps, `~109–124 steps/s` — `~1.3×` frente a 1 env):**
  - Retorno promedio: **`-9.85`**, pasos avg: **`557.7`**, líneas totales: **`0`**, updates: `33,291`, `mean_loss`: `0.0168`.
- **Auditoría `final.pt` (seeds `100–104`, bajo `survival_v3`):**
  - `ret=-13.80`, `steps=407.8`, `locks=12.4`, `holes=54.6`, `bump=23.0`, `max_row=4.8`, `score=13.0`.
  - Acciones: **`right 52%, down 22%, NOOP 10%, A 6%, left 6%, B 5%`** (colapsó hacia la pared derecha + `down`).

## Experimento 9 — `PPOAgent` (`num_envs=8`, `Nature`, `survival_v3`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-PPO-nature-survival_v3-lvl9-skip2-e8-20261220T161644Z-{train,test}.jsonl`
**Checkpoints:** `runs/Tetris-PPO-nature-survival_v3-lvl9-skip2-e8-20261220T161644Z-{best,final}.pt`
**Duración:** **`4.15m`** (`236.3s` train + `12.7s` test)

- **Train (`122,880` steps, `120` updates, `179` eps, **`523 steps/s`** — `5.7×` más rápido que DQN 1-env y `4.7×` vs. DQN `e=8`):**
  - Retorno avg: **`-8.82`**, pasos avg: **`668.8`**, **`lines=2`**, entropía final: **`1.68`** *(casi uniforme; `log(6)=1.79`)*, `kl=0.0000`.
- **Test greedy (`5` eps):** `ret=-14.64`, `steps=613.4`, `lines=0`.
- **Auditoría `final.pt` (seeds `100–104`):** `ret=-15.91`, `steps=581.0`, `locks=13.6`, `holes=67.6`, `bump=23.2`, `max_row=5.4`. Acciones: **`left 62%, A 26%, right 10%, NOOP 3%`**.

## Experimento 10 — `PPOAgent` (`num_envs=8`, `Nature`, `survival_v4`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-PPO-nature-survival_v4-lvl9-skip2-e8-20261220T162059Z-{train,test}.jsonl`
**Checkpoints:** `runs/Tetris-PPO-nature-survival_v4-lvl9-skip2-e8-20261220T162059Z-{best,final}.pt`
**Duración:** **`4.06m`** (`234.7s` train + `9.0s` test)

- **Train (`122,880` steps, `120` updates, `172` eps, **`529 steps/s`**):**
  - Retorno avg: **`-24.12`**, pasos avg: **`695.5`**, `lines=1`, entropía final: **`1.71`**, `kl=0.0000`.
- **Test greedy (`5` eps):** `ret=-18.89`, `steps=443.0`, `lines=0`.
- **Auditoría `final.pt` (seeds `100–104`):** `ret=-16.43`, `steps=459.4`, `locks=10.8`, `holes=30.0`, `bump=40.4`, `max_row=4.4`. Acciones: **`B 69%, A 30%, left 1%`** *(volvió al pilar vertical central: `Δholes=-0.5` volvió a dominar)*.

### Conclusiones de Exp. 8–10

1. **Salto de velocidad enorme con PPO vectorizado:** **`523–529 steps/s`** en `mps` (`4.1m` por `123k` pasos) frente a `112 steps/s` en DQN vectorizado y `26–45 steps/s` en `IMPALA` DQN. **Ahora sí es viable entrenar `1M` pasos en `~30 min`.**
2. **`survival_v3` > `survival_v4`:** subir `Δholes` a `-0.5` y bajar `row_potential` a `2.0` (`v4`) **resucitó el *reward hack* del pilar central** (`B 69% + A 30%`, `10.8` locks). `v3` mantuvo el tablero abierto y sacó **`2` líneas en `4.15m`**.
3. **Por qué la política de PPO seguía casi aleatoria (`ent=1.68–1.71`):** `ent_coef=0.02` + solo `120` updates con `lr` decayendo a `0` no alcanzó a bajar la entropía desde `log(6)=1.79`.
4. **Siguiente experimento recomendado:** `PPOAgent` sobre **`survival_v3`** con **`ent_coef=0.005–0.01`**, **`total_timesteps=1_000_000`** (`~31 min` con `nature` en `mps`, o probar `arch=impala` en PPO aprovechando que ahora solo actualiza cada `1024` pasos).

## Auditoría y limpieza de código (post-Exp. 10)

**Fecha:** 2026-12-20

Revisión completa de los bucles de entrenamiento, reward shaping, agentes y chequeos estáticos antes de escalar a corridas de `1M` pasos.

### Hallazgos corregidos

1. **PPO entrenaba sobre pasos dummy de *autoreset* y no hacía bootstrap en truncaciones (`train_ppo.py`, `rl/agents/ppo_agent.py`):**
   - Con `AutoresetMode.NEXT_STEP`, el paso posterior a cada fin de episodio guardaba la observación terminal `s_T` con una acción ignorada y propagaba `γ·V(s'_0) - V(s_T)` hacia `s_T` en GAE.
   - Ahora se mantiene `valid_buf` (y `active_mask`) para excluir esos pasos de `global_steps`, `push_obs_batch()`, `act_batch()`, GAE y minibatches; verificado en smoke test (`eps=2` → `steps=126` de `128`).
   - Al truncar por `TimeLimit`, se agrega `γ·V(s_T)` directamente a `rewards_buf` sin alterar `ep_returns`, manteniendo `dones=1.0` para cortar GAE entre episodios.
2. **Recompensa `survival_v1`–`v4` fragmentada durante la animación de borrado de línea (`rl/environments/tetris.py`):**
   - Verificado en vivo (2 líneas con pieza `O`, `frame_skip=1`): antes, `survival_v3` emitía `+3.20` en `t=38` (lock), **`-3.80` en `t=41`** y **`-3.80` en `t=42`** (bonos de lock falsos + caída de `row_potential` mientras la NES borraba filas) y `+40.00` recién en `t=59` (**18 frames después**).
   - Se unificaron `survival_v1`–`v4` en `SurvivalRewardConfig` + `_compute_survival_reward()`: al detectar filas llenas se calcula todo sobre el tablero ya despejado, se acredita `lock_bonus + line_weight * n_full²` **atómicamente en `t=38`** y se ignoran los frames intermedios hasta que `number_of_lines` refleja `_pending_lines` (verificado en `v2`: `41.5`, `v3`: `35.2`, `v4`: `57.94`, `pending_end=0`).
3. **Aclaración sobre `kl=0.0000` en Exp. 9–10 (`train_ppo.py`, `rl/agents/ppo_agent.py`):**
   - En el checkpoint `Tetris-PPO-nature-survival_v3-...-final.pt`, la norma de `actor.weight` subió de `0.0245` (init ortogonal `std=0.01`) a **`0.5394`** (`22×`): **PPO sí actualizó los pesos**.
   - El `kl=1.9e-6` y `clipfrac=0.0` reportados provenían solo de `last_stats` (update `120/120`), cuando el *decay* lineal había bajado `lr` a `2.08e-6` (`0.83%` de `2.5e-4`). Ahora se guarda `stats_history` completo (con `update` y `lr`) en el JSONL.
4. **Correcciones adicionales y refactor:**
   - `rl/agents/vision.py`: helper compartido (`FrameStackState` con `peek_obs_batch`, `preprocess_frame`, `ImpalaConvSequence`, `select_device`, `extract_n_actions`, `to_normalized_tensor`).
   - `PPOAgent`: firma `update_policy(..., truncated=False)` compatible con `Agent`, `bootstrap_values()` público (sin acceder a atributos privados desde `train_ppo.py`) y `solve_condition` aplicado en episodios de entrenamiento.
   - `DeepQAgent`: `pick_actions(..., active_mask=...)` evita inferencia en envs inactivos/exploratorios, `_last_frame`/`_last_frames` se validan por identidad y se invalidan tras consumirse, `update_policy()` hace narrowing de `replay_buffer` y `loss_history` pasa a acumulador escalar (`mean_loss`).
   - `Experiment` / CLIs: `ExperimentResults([])` ya no falla con `IndexError`; `test()` usa `seed=args.seed + 1000` en `main.py` y `train_ppo.py` para evaluaciones reproducibles; `train_ppo.py` expone `--gamma`, `--gae-lambda` y `--max-grad-norm`; `QAgent` enmascara `done=True`.
   - Limpieza: eliminados `tetris.py` legado de raíz y `notebooks/pytorch.ipynb`, y corregidos `rl/environments/__init__.py` y `environment.py`.
   - Verificación: `ruff check .` y `ty check .` sin errores en todo el repositorio.

### Segunda pasada de auditoría y limpieza (post-Exp. 10)

1. **`NaN` en normalización de ventajas de PPO (`rl/agents/ppo_agent.py`):**
   - Con `valid_mask`, un último minibatch podía quedar con tamaño `1` (`batch_size % minibatch_size == 1`), donde `tensor.std()` (default `correction=1`) devuelve `NaN` y rompe `Categorical(logits=...)`.
   - Se movió la normalización al rollout válido completo usando `std(correction=0) + 1e-8` y fallback a `zeros_like` si `batch_size == 1`. Verificado con `5` válidos / `minibatch_size=4` y `1` válido (sin `NaN`).
2. **Validación y estado de checkpoints (`rl/agents/vision.py`, `rl/agents/deep_q_agent.py`, `rl/agents/ppo_agent.py`):**
   - Helper compartido `validate_checkpoint_config(payload, expected)` llamado en `load()` para fallar rápido ante incompatibilidades de `arch`, `n_actions`, `frame_stack`, `use_roi` o `include_next_piece` (compatibilidad retroactiva verificada con checkpoints previos de `runs/`).
   - `DeepQAgent.save()`/`load()` ahora persiste y restaura `loss_stats` (`last_loss`, `_loss_sum`, `_loss_count`) cuando `include_optimizer=True`.
3. **Edge case de muestreo en `MultiEnvReplayBuffer` (`rl/agents/deep_q_agent.py`):**
   - Se agregó `MultiEnvReplayBuffer.sampleable_count()` y se exige `sampleable_count() > 0` antes de llamar `_optimize_step()` en `update_policy()` y `update_policy_batch()`.
4. **Impacto en arranque de workers (`rl/experiment.py`, `rl/environments/tetris.py`, `rl/environments/environment.py`):**
   - `matplotlib.pyplot` y `seaborn` pasaron a importación diferida dentro de `ExperimentResults.plot_metric_evolution()`.
   - `EpisodeResults` se importa bajo `if TYPE_CHECKING:` en `environment.py` y `tetris.py`, evitando arrastrar `rl.experiment` en cada worker (`spawn`) de `AsyncVectorEnv`.
   - Medido: `import rl.experiment` costaba **`4.25s` en el padre + `~3.5–3.75s` por worker**; tras el cambio, el import frío de `rl.environments.Tetris` bajó a **`0.066s`** (`matplotlib`/`seaborn` sin cargar) y `make_vector_env(8) + reset(seed=42)` completó en **`2.72s`**.
5. **Limpieza y reducción de duplicación (`rl/experiment.py`, `rl/agents/vision.py`, `rl/agents/deep_q_agent.py`, `rl/environments/tetris.py`, `main.py`, `train_ppo.py`):**
   - Extraído `VectorEpisodeTracker` en `rl/experiment.py` (con `time.perf_counter()` en lugar de `time.time()`), reutilizado por `Experiment.train_vectorized()` y `train_ppo.py`.
   - Constantes compartidas `OBS_SIZE`/`OBS_SHAPE` en `rl/agents/vision.py`, `_EMPTY_TILE = 239` en `rl/environments/tetris.py`, `_build_nature_conv()` compartido entre `QNetwork` y `DuelingQNetwork`, y `disable_env_checker=not inner_copy_screen` en `Tetris.make_env()`.
   - `main.py` y `train_ppo.py` cierran el entorno individual durante el entrenamiento vectorizado y lo reabren solo para `test()`.
   - Verificado: `ruff format --check`, `ruff check`, `ty check` y smoke tests de `main.py` (`num_envs=2`) y `train_ppo.py` (`num_envs=2`) en limpio.
6. **Notas de comportamiento verificadas (no son bugs de entrenamiento):**
   - **Aperturas de NES Tetris (`17 / 49` pares `(current_piece, next_piece)`):** al aislar frame por frame en `_did_reset()`, NES Tetris elige **ambas** piezas iniciales en un solo frame (`f=3`) desde el LFSR `0x0017:0x0019` (correlación nativa de 1 paso). Incluso re-sembrando `0x0017:0x0019` en cada frame o variando el número de frames previos persiste `17 / 49`; no se altera el RNG del juego. `_did_reset()` se simplificó a llamar `_set_seed()` una sola vez antes del loop de 14 frames.
   - `experiment.test()` en `main.py` y `train_ppo.py` evalúa los pesos finales en memoria (`final.pt`), no `best.pt`.
   - `PPOAgent.pick_action(state, exploration_factor)` hace muestreo estocástico puro de `Categorical(logits)` para cualquier `exploration_factor > 0` (no ε-greedy).

## Experimento 11 — `PPOAgent` (`Nature`, `survival_v3`, `tap_release=True`, `512k` pasos, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-PPO-nature-survival_v3-lvl9-skip2-tap-e8-20261220T175541Z-{train,test,test-stoch}.jsonl`
**Checkpoints:** `runs/Tetris-PPO-nature-survival_v3-lvl9-skip2-tap-e8-20261220T175541Z-{best,final}.pt`
**Config:** `arch=nature`, `reward_mode=survival_v3`, `level=9`, `frame_skip=2`, `tap_release=True`, `num_envs=8`, `num_steps=128`, `total_timesteps=512_000` (`500` updates, `511,389` pasos activos), `ent_coef=0.008`, `lr=2.5e-4` (decay lineal), `seed=42`.
**Duración:** `17.16m` (`991.1s` train + `38.7s` test greedy & stochastic)

- **Train (`611` eps, `~517 steps/s`):**
  - Retorno global: **`-3.78`** (`min -25.82`, **`max +26.76`**), pasos avg: **`829.6`**, **`lines=14`** (`14` episodios con `1` línea).
  - Entropía: **`1.79 → 1.27–1.41`** (`upd 250`: `ret=+0.44`, `len=939.5`, `lines=6`, `ent=1.31`).

| Bloque (122 eps) | Retorno avg | Pasos avg | Líneas |
| --- | ---: | ---: | ---: |
| `000–121` | `-10.00` | `618.4` | `0` |
| `122–243` | `-4.81` | `849.1` | `4` |
| `244–365` | `-2.10` | `900.6` | `2` |
| `366–487` | `-1.21` | `897.1` | `3` |
| `488–610` | **`-0.81`** | `882.2` | **`5`** |

- **Evaluación (`5` eps, `seed=1042..1046`):**
  - **Greedy:** `ret=-1.82` (`min -9.62`, `max +1.22`), `len=786.4`, `lines=0`.
  - **Stochastic:** **`ret=+1.30`** (`min -2.25`, **`max +8.61`**), `len=891.6`, `lines=0`.
- **Auditoría `final.pt` (`seeds 100–104`):**
  - **Greedy:** `ret=-1.09`, `len=819.8`, **`locks=23.6`**, `holes=69.0`, **`bump=15.8`**, **`max_row=7.4`**, `lines=0`. Acciones: **`down 29%, left 28%, right 22%, B 21%, NOOP 1%, A 0%`**.
  - **Stochastic:** `ret=-3.18`, `len=838.2`, `locks=23.2`, `holes=71.4`, `bump=19.2`, `max_row=7.6`, `lines=0`. Acciones: `down 26%, left 24%, B 18%, right 17%, NOOP 9%, A 6%`.
- **Rollouts observados en vivo (GUI NES, `final.pt`):** `greedy seed=100`: `798` pasos, `ret=-2.02`, `score=21`; `greedy seed=101`: `767` pasos, `ret=-3.36`, `score=11`; `stochastic seed=102`: `773` pasos, `ret=-9.38`, `score=10` (visualmente todavía caótico).
- **Lectura clave:** primera curva de aprendizaje monotónica en todos los bloques (`-10.00 → -0.81`), sin colapso en `greedy` gracias a `tap_release`, máximo histórico de piezas colocadas (`23.6`) y tablero más plano (`bump=15.8`, `max_row=7.4`). El principal freno restante es el alto número de huecos (`69.0`) y que la política aún no ha convergido (`ent=1.41`).

## Experimento 12 — `PPOAgent` (`Nature`, `survival_v5`, `tap_release=True`, `256k` pasos, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-PPO-nature-survival_v5-lvl9-skip2-tap-e8-20261220T181854Z-{train,test,test-stoch}.jsonl`
**Checkpoints:** `runs/Tetris-PPO-nature-survival_v5-lvl9-skip2-tap-e8-20261220T181854Z-{best,final}.pt`
**Config:** idéntica a Exp. 11 salvo `reward_mode=survival_v5` (`holes_weight=0.4`) y `total_timesteps=256_000` (`250` updates).
**Duración:** `9.04m` (`502.5s` train + `40.1s` test)

- **Train (`326` eps, `~510 steps/s`):**
  - Retorno global: **`-13.23`**, pasos avg: **`772.7`**, **`lines=6`**, entropía final: **`1.67`** (vs. `1.31` en Exp. 11 en `upd 250`).
- **Evaluación (`5` eps, `seed=1042..1046`):**
  - **Greedy:** `ret=-12.10`, `len=943.4`, `lines=0`.
  - **Stochastic:** `ret=-13.89`, `len=855.6`, `lines=0`.
- **Auditoría `final.pt` (`greedy`, `seeds 100–104`):** `ret=-10.05`, `len=928.0`, `locks=21.8`, `holes=66.8`, `bump=21.8`, **`max_row=7.8`**, `lines=0`. Acciones: `right 33%, left 26%, A 22%, NOOP 18%, down 1%`.
- **Lectura clave:** subir `holes_weight` de `0.3 → 0.4` frenó la caída de entropía (`1.67` vs. `1.31` al mismo punto `upd 250`), aunque mantuvo las mismas `6` líneas y episodios largos (`943` pasos en test greedy).

## Experimento 13 — `PPOAgent` (`IMPALA`, `survival_v3`, `tap_release=True`, `256k` pasos, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-PPO-impala-survival_v3-lvl9-skip2-tap-e8-20261220T182839Z-{train,test,test-stoch}.jsonl`
**Checkpoints:** `runs/Tetris-PPO-impala-survival_v3-lvl9-skip2-tap-e8-20261220T182839Z-{best,final}.pt`
**Config:** idéntica a Exp. 11 salvo `arch=impala` y `total_timesteps=256_000` (`250` updates).
**Duración:** `19.67m` (`1130.7s` train + `49.2s` test)

- **Train (`294` eps, `~227 steps/s` — `~2.2×` más lento que `Nature`):**
  - Retorno global: **`-5.58`**, pasos avg: **`853.4`**, **`lines=4`**, entropía final: **`1.67`** (pico en `upd 125`: **`ret=+0.48`, `len=994.9`, `ent=1.48`**).
- **Evaluación (`5` eps, `seed=1042..1046`):**
  - **Greedy:** `ret=-4.18`, `len=829.6`, `lines=0`.
  - **Stochastic:** `ret=-6.44`, `len=856.4`, `lines=0`.
- **Auditoría `final.pt` (`greedy`, `seeds 100–104`):** `ret=-9.50`, `len=713.4`, `locks=15.6`, `holes=54.2`, `bump=37.6`, `max_row=6.0`, `lines=0`. Acciones: `B 61%, left 16%, right 14%, A 7%, NOOP 2%`.
- **Lectura clave:** `IMPALA` despegó en la mitad de muestras que `Nature` (`upd 125` ya positivo con `len=995`), pero luego osciló (`-7.62 → -1.77 → -4.61`) al enfriarse el `lr` lineal en `250` updates y cuesta `2.2×` más tiempo por paso; por minuto de reloj, `Nature` (`517 steps/s`) sigue siendo más rentable para control puro.

## Experimento 14 — `AfterstateAgent` (`CNN 20×10` + `next_piece`, BFS con *tucks/spins*, `level=9`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-Afterstate-CNN-lvl9-20261220T184933Z-{train,test}.jsonl`
**Checkpoints:** `runs/Tetris-Afterstate-CNN-lvl9-20261220T184933Z-{best,final}.pt`
**Script:** `train_afterstate.py` (`rl/environments/placements.py`, `rl/agents/afterstate_agent.py`)
**Config:** `level=9`, `episodes=400`, `max_pieces=500`, reward limpio (`survival=+0.1/pieza`, `line_weight=1.0 * lines²`, `game_over=-5.0`, **sin shaping de huecos/altura/bumpiness**), `batch_size=256`, `min_buffer_size=500`, `target_update_freq=500`, `lr=3e-4`, `eps: 1.0 → 0.02` (40%), `seed=42`.
**Duración:** **`12.10m`** (`726.2s` train, `11,349` piezas, `10,850` updates, `~15.6 pcs/s`)

- **Train (`400` eps):**
  - **Líneas totales: `265`** (**`19×` más** que el mejor PPO en menos tiempo).
  - Evolución monotónica por bloque de `40` episodios:
    - `ep 001–040`: `avg_ret=-2.59`, `pcs=22.6`, `avg_lines=0.15` (`6` líneas)
    - `ep 081–120`: `avg_ret=-2.27`, `pcs=24.0`, `avg_lines=0.33`
    - `ep 121–160`: `avg_ret=-1.63`, `pcs=27.1`, `avg_lines=0.65`
    - `ep 281–320`: `avg_ret=-1.00`, `pcs=31.5`, `avg_lines=0.80`
    - `ep 321–360`: `avg_ret=-0.64`, `pcs=32.1`, `avg_lines=1.10`
    - `ep 361–400`: **`avg_ret=-0.53`, `pcs=32.2`, `avg_lines=1.20`** *(aún en ascenso al terminar)*
- **Evaluación greedy (`5` eps, `seed=1042..1046`):**
  - **Retorno promedio: `+1.44`**, **piezas promedio: `38.4`**, **líneas promedio: `2.20` (`11` líneas totales, `max=4` en un episodio)** — primer agente en toda la bitácora que limpia líneas de forma consistente en `test` greedy (Exp. 1–13 sacaron `0` líneas en test).
  - **Rollouts verificados en vivo (GUI NES, `final.pt`, greedy):** `seed=1042`: `45` piezas, `4` líneas, `score=2043`, `ret=+5.50`; `seed=1043`: `42` piezas, `3` líneas, `score=1399`, `ret=+2.20`; `seed=1044`: `35` piezas, `2` líneas, `score=997`, `ret=+0.50`.
- **Lectura clave:** la combinación **Afterstate CNN `20×10` + BFS (*tucks/spins*) + Double-TD** aprendió sola a evitar huecos y limpiar líneas **sin ningún reward shaping manual**, con solo `11.3k` piezas (`12 min`) y todavía lejos de saturar.
- **Verificaciones previas al lanzamiento de Exp. 14–15 (sesión `09`):**
  - **T-Spin Double forzado en el BFS:** tablero con techo en `(17, 3)` y pozo T; caída vertical y deslizamientos laterales bloqueados (`False`), mientras el BFS encontró `((4, 0, 1), (4, 18, 1), (4, 18, 2))` (baja como `Tr` y rota `Tr → Td` bajo el techo, `d_lines=2`).
  - **Smoke test Exp. 14 (`8.7s`, CPU, `5` eps):** `3` líneas en train y `1.00` línea/ep en test greedy (`2/2` eps).
  - **Compuerta `100.00%` pre-`SimTetrisPlacementEnv`:** la primera verificación cerró en `39/40` (`97.5%`). Tras dos fixes en `placements.py` (`-1` paso de margen en el presupuesto de gravedad del BFS y preservar transiciones lateral↔rotación en `_extract_waypoints()`), alcanzó **`597/597` (`100.00%`)** contra el NES real (**`311/311`** con política de Exp. 14, **`286/286`** con política aleatoria y T-Spin Double en vivo).

## Experimento 15 — `AfterstateAgent` escalado sobre `SimTetrisPlacementEnv` (`1,500` eps, `test` en NES real, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-Afterstate-CNN-sim-lvl9-20261220T192311Z-{train,test}.jsonl`
**Checkpoints:** `runs/Tetris-Afterstate-CNN-sim-lvl9-20261220T192311Z-{best,final}.pt`
**Config:** `--sim`, `level=9`, `episodes=1500`, `test_episodes=10` *(en NES real)*, `max_pieces=500`, `train_every=2`, `batch_size=256`, `min_buffer_size=1000`, `target_update_freq=500`, `lr=3e-4`, `eps: 1.0 → 0.02` (30%), `seed=42`.
**Duración:** **`13.44m`** (`806.3s` train, `52,411` piezas, `25,706` updates, **`~65.0 pcs/s`** — `4.2×` más rápido que Exp. 14)

- **Train (`1,500` eps, `3,449` líneas totales):**
  - `ep 151`: `avg_ret=-2.73`, `pcs=21.7`, `avg_lines=0.09`, `loss=0.0184`
  - `ep 451`: `avg_ret=+0.02`, `pcs=31.8`, `avg_lines=1.76`, `loss=0.0515`
  - `ep 751`: `avg_ret=+1.64`, `pcs=37.9`, `avg_lines=2.77`, `loss=0.1001`
  - **`ep 1201` (pico):** **`avg_ret=+3.14`**, **`pcs=41.4`**, **`avg_lines=3.73`** (episodios individuales de hasta `7+` líneas)
  - `ep 1500`: `avg_ret=+2.32`, `pcs=39.3`, `avg_lines=3.05`, `loss=0.1323` *(meseta / leve regresión)*
- **Evaluación greedy en NES real (`10` eps, `seed=1042..1051`):**
  - `ret=+1.23`, `pcs=37.3`, `lines=2.10` (`21` líneas totales, `max=3`).
- **Diagnóstico de la meseta en `~3–4` líneas/ep:**
  - `AfterstateNet` (3 convs `3×3` → `Flatten(3200) → Linear(256)`) solo tiene un campo receptivo local de `7×7` (no ve filas completas de `10` cols ni huecos profundos bajo el techo de una columna) y **`~820k` parámetros** en la capa `Flatten → Linear` que sobreajustan posiciones absolutas (el `loss` subió de `0.018 → 0.132` sin *decay* de `lr`).
  - El cuello de botella ya no es velocidad ni el simulador (`65 pcs/s`, `100%` fiel al NES), sino la **arquitectura de `AfterstateNet`** (necesita visión global por fila y columna) y la estabilidad del TD (`lr` constante / objetivo de líneas).

## Experimento 16 — `AfterstateAgent` (`KataGo ResNet 20×10`, reward `nes`, Polyak, `--sim`, 1-ply & 2-ply en NES real, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-Afterstate-resnet-nes-sim-lvl9-20261220T194851Z-{train,test,test-2ply}.jsonl`
**Checkpoints:** `runs/Tetris-Afterstate-resnet-nes-sim-lvl9-20261220T194851Z-{best,final}.pt`
**Config:** `arch=resnet` (`KataGoAfterstateNet`, `397,267` params: 4 bloques residuales `3×3` sin downsampling + `GroupNorm` + Global Mean/Max Pooling + pooling por fila/columna + *bottleneck* `1×1`), `--sim`, `level=9`, `episodes=1000`, `test_episodes=10` *(NES real)*, `max_pieces=500`, `reward_mode=nes` (`2.0 / 5.0 / 15.0 / 60.0` según ratio real NES `40/100/300/1200`, `survival_bonus=0.01`, `game_over=-5.0`), `tau=0.005` (Polyak), `lr=3e-4 → 3e-5` (lineal), `batch_size=256`, `train_every=2`, `eps: 1.0 → 0.02` (30%), `seed=42`.
**Duración:** `52.12m` (`2988.5s` train, `38,132` piezas, `18,567` updates, `~12.8 pcs/s`; `134.5s` test 1-ply + 2-ply)

- **Train (`1,000` eps, `2,849` líneas totales):**
  - `ep 101`: `eps=0.67`, `avg_lines=0.13`, `pcs=22.8`, `avg_ret=-4.51`, `loss=0.0128`
  - `ep 201`: `eps=0.35`, `avg_lines=0.61`, `pcs=26.6`, `avg_ret=-3.51`, `loss=0.0255`
  - `ep 301`: `eps=0.02`, `avg_lines=2.35`, `pcs=36.3`, `avg_ret=+0.08`, `loss=0.0676`
  - **`ep 401` (pico):** **`avg_lines=5.10`**, **`pcs=46.3`**, **`avg_ret=+5.75`**, `loss=0.0820` (`best.pt` guardado en `ep 363`: **`17` líneas**, `79` piezas, `score=6800`, `ret=+29.79`)
  - `ep 501–1000`: ligera regresión/meseta TD (`avg_lines=3.54 → 3.85 → 3.28 → 3.54 → 3.15 → 2.99`, `loss` subió a `0.16–0.21`)
- **Evaluación greedy en NES real (`10` eps, `seed=1042..1051`):**
  - **`final.pt` (1-ply):** `ret=+0.98`, `pcs=37.8`, **`lines=2.60`** (`max=11`)
  - **`final.pt` (2-ply):** **`ret=+14.06`**, `pcs=55.7`, **`lines=9.00`** (**`max=21`**)
  - **`best.pt` (1-ply):** **`ret=+4.25`**, `pcs=45.5`, **`lines=4.40`** (`max=7`) — **`2×`** el mejor 1-ply previo (Exp. 14/15)
  - **`best.pt` (2-ply):** **`ret=+17.72`**, **`pcs=61.6`**, **`lines=10.90`** (**`max=20`**) — **`5×`** el mejor test previo en NES real
- **Lectura clave:**
  1. `KataGoAfterstateNet` + reward `nes` + Polyak rompió claramente el techo de `2.2` líneas/ep (llegando a `4.40` líneas/ep en 1-ply y **`10.90` líneas/ep en 2-ply**, `max=21`, todo en el NES real sin ningún shaping de huecos).
  2. El *2-ply lookahead* estilo StackRabbit multiplicó el desempeño **`2.5×–3.5×`** gratis sobre la misma red `V(s')`.
  3. Aun con Polyak y LR decay, TD(0) off-policy volvió a degradarse después del pico en `ep 363–401` (`loss: 0.08 → 0.21`), confirmando que el siguiente salto estructural está en **Afterstate PPO** (GAE on-policy sin *deadly triad*) o **TD n-step / checkpointing por evaluación periódica**.
- **Nota sobre el smoke test previo (`10.7s`, `10` eps, `136` updates):** sacó **`7.50` líneas/ep (`max=10`) en 1-ply NES real** — triplicando de golpe a Exp. 14/15. Parecía contradecir el `ep 101` de Exp. 16 solo porque `eps_decay_frac=0.3` bajó `eps` a `0.02` en **3 episodios** en el smoke test frente a **300 episodios** en Exp. 16.

## Auditoría técnica, optimizaciones MPS y piloto de calibración (post-Exp. 16)

**Fecha:** 2026-12-20
**Archivos tocados:** `rl/agents/afterstate_agent.py`, `rl/environments/placements.py`, `train_afterstate.py`
**Verificación:** `uvx ruff format`, `uvx ruff check` y `uvx ty check` sin errores.

### 1. Hallazgos de auditoría y correcciones aplicadas
- **Bug probabilístico en `select_placement_2ply`:** se promediaba `V(s'')` uniforme (`1/7`) sobre las 7 piezas. El generador de NES Tetris es **1-reroll** (como ya implementa `SimTetrisPlacementEnv._sample_piece_type`): dada la 2.ª pieza, repetirla tiene probabilidad **`1/49`** (`2.0%`) y cada otra pieza **`8/49`** (`16.3%`). Se sobreponderaba **7×** la repetición consecutiva. Corregido en `_score_boards_expected_next()`.
- **7× cómputo redundante en `select_placement_2ply`:** `next_pieces` entra en `head` después de los ResBlocks y poolings, pero se corría el backbone completo 7 veces (con 7 transferencias CPU↔MPS). Se separó `encode_boards()` y `score_from_features()` en `AfterstateNet` y `KataGoAfterstateNet`: ahora el backbone corre **1 sola vez** y el `head` evalúa las 7 piezas en un único batch en GPU (`max_diff = 5.96e-08` vs suma ponderada naive).
- **Evaluación periódica greedy (`--eval-every 100`, `--eval-episodes 10`):** `best.pt` ahora se selecciona por `(avg_lines, avg_reward)` con `eps=0` en lugar del ruido de episodios de entrenamiento (`--eval-every 0` mantiene el comportamiento previo).
- **Reward terminal exacto:** en `train_afterstate.py`, cuando `term=True`, se almacena el `reward` retornado por `env.step()` en lugar de `-env.game_over_penalty` fijo (incluye `d_lines` si hubo clear antes de morir).
- **Escala de loss / calibration:** expuesto `--loss-beta` en `AfterstateAgent` (`nn.SmoothL1Loss(beta=loss_beta)`) y `train_afterstate.py` (default `1.0`). Con `reward_mode=nes` y `line_weight=2.0`, un Tetris vale `+60.0` vs `game_over=-5.0`, y `beta=1.0` satura el gradiente a `±1`.
- **Métricas de diagnóstico en logging:** agregados `mean_q`, `max_q` y `grad_norm` (`q=<mean>/<max> gn=<grad_norm>`) en cada log de entrenamiento.
- **LR schedule estándar:** warmup lineal (`--lr-warmup-frac 0.05`) seguido de decay coseno hasta `--lr-end`.
- **Capacidad configurable:** expuestos `--channels` (default `64`) y `--num-blocks` (default `4`) sin romper compatibilidad con checkpoints previos.
- **Limpieza menor:** eliminada rama redundante `elif y < wy:` en `TetrisPlacementEnv.step()`.
- **Descartado por ahora:** *early stopping* (en Afterstate TD hay mesetas largas seguidas de saltos y aún no se ha justificado un corte automático).

### 2. Benchmarks de rendimiento en `mps` (PyTorch 2.16.0)

**Desglose de latencia:**
- `SimTetrisPlacementEnv` + BFS: **`0.51 ms/pc`** (`~1,944 pcs/s`)
- `select_placement` (1-ply, 34 opciones): **`8.20 ms/pc`**
- `select_placement_2ply` (top-8): **`355.48 ms/pc` → `49.59 ms/pc` (`7.17×` más rápido)**
- `opt_step(b=256)` (`KataGoAfterstateNet`, `397k` params): **`~233–252 ms` en `mps`** vs **`723.63 ms` en `cpu`** (`fwd=65.11 ms`, `fwd+bwd=195.97 ms`, `full=232.09 ms`, `polyak=0.54 ms`)

**Precisión en `mps` (`opt_step`, `b=256`):**
| Precisión | Tiempo / update | vs `fp32` |
|---|---|---|
| **`fp32`** | **`233.33 ms`** | **1.00× (elegida)** |
| `fp16` | `259.09 ms` | 0.90× (overhead de casting) |
| `bf16` | `285.17 ms` | 0.82× (overhead de casting) |

**Ablación de kernels/arquitectura en `mps` (`KataGoAfterstateNet`):**
| Variante | Batch | Tiempo / update | vs baseline |
|---|---|---|---|
| `resnet c=64 b4 (GroupNorm)` | 256 | **`199.70 ms`** | 1.00× |
| `resnet c=64 b4 (BatchNorm)` | 256 | `211.51 ms` | 0.94× |
| `resnet c=64 b4 torch.compile` | 256 | `199.59 ms` | 1.00× (sin ganancia) |
| `resnet c=64 b4 (GroupNorm)` | 128 | `113.11 ms` | 1.77× por step (mitad de muestras) |
| **`resnet c=32 b4 (GroupNorm)`** | **256** | **`85.05 ms`** | **2.35× más rápido** |

### 3. Piloto corto de `train_every` y calibración `line_weight` / `loss_beta` (`80` eps, `SimTetrisPlacementEnv`, eval greedy `10` eps)

| Config | `wall` | `pcs/s` | `updates` | `mean_loss` | `eval_lines` (max) | `eval_pcs` |
|---|---|---|---|---|---|---|
| `te=8 lw=0.5 b=1` | `55.1s` | **`47.4`** | `289` | `0.102` | `2.70` (`8`) | `38.2` |
| `te=4 lw=0.5 b=1` | `89.2s` | `27.7` | `545` | `0.059` | `2.30` (`8`) | `35.1` |
| `te=4 lw=2.0 b=1` | `113.6s`* | `23.3`* | `588` | `0.079` | **`3.70`** (`7`) | **`41.3`** |
| `te=4 lw=2.0 b=10` | `98.1s` | `26.5` | `575` | `0.007`† | **`3.80`** (**`10`**) | **`41.3`** |

*\*Nota: la 3.ª fila coincidió ~50s en `mps` con el benchmark de arquitectura; solo su `wall`/`pcs/s` tuvo contención (`eval_lines`, `loss` y `updates` no se ven afectados).*
*†`SmoothL1Loss(beta=10)` no es comparable en magnitud con `beta=1`.*

**Lectura del piloto:**
- Bajar `line_weight` a `0.5` **empeoró** el desempeño (`2.30–2.70` vs `3.70–3.80`): la señal fuerte de líneas (`lw=2.0`) importa.
- `te=4 lw=2.0 b=10` fue la mejor config (`3.80` líneas/ep, `max=10`, `26.5 pcs/s` — **`2.1×`** más rápido que Exp. 16 con `te=2`).

### 4. Ablación `channels × n_step` (`120` eps, `Sim`, `te=4, lw=2.0, b=10`, warmup+cosine, eval greedy `15` eps)

Se implementó `n_step` (`TD(n)`) en `AfterstateAgent` (`flush_nstep()` en truncación y `discounts` exactos por transición en `AfterstateReplayBuffer`) y `--n-step` en `train_afterstate.py`. Verificado con `ruff`, `ty` y test matemático exacto de `n_step=3`.

| Config | Params | `wall` | `pcs/s` | `updates` | `mean_loss` | `q` (`mean/max`) | `eval_lines` (max) | `eval_pcs` |
|---|---|---|---|---|---|---|---|---|
| `c=32 n=1` | `166,451` | `63.0s` | **`58.9`** | `854` | `0.0058` | `0.47 / 4.28` | `2.67` (`6`) | `38.7` |
| `c=32 n=3` | `166,451` | `74.3s` | `52.6` | `902` | `0.0147` | `-0.55 / 4.76` | `3.00` (`11`) | `39.0` |
| **`c=64 n=1`** | **`397,267`** | `174.7s` | `23.6` | `954` | `0.0059` | `0.72 / 6.45` | **`6.00`** (`12`) | **`46.0`** |
| `c=64 n=3` | `397,267` | `169.9s` | `26.3` | `1,041` | `0.0143` | `1.82 / 9.54` | `5.13` (**`13`**) | `43.7` |

**Lecturas:**
- **`c=64` domina claramente a `c=32`** (`6.00` vs `2.67` líneas/ep en solo `120` eps y `<3 min`). En **1-ply** ya supera el mejor `4.40` líneas/ep de Exp. 16.
- **`n=1` vs `n=3` sigue abierto**: con 1 seed y 15 eps de eval, `6.00` vs `5.13` es rampa temprana y dentro del ruido (en `c=32` se invirtió el orden, y en `c=64` `n=3` alcanzó `max=13`). `n=1` muestra menor varianza/sesgo off-policy (`q=0.72/6.45` vs `1.82/9.54`), pero conviene comparar ambos en corridas más largas o con varias seeds.

### 5. Ablación `top_k` en `2-ply` fusionado con `1-reroll` (`best.pt` Exp. 16, `10` eps, NES real)

| `top_k` | `wall` | `ret` | `pcs` | `lines` (max) |
|---|---|---|---|---|
| `8` | `46.7s` | `+17.41` | `61.2` | `10.80` (`20`) |
| **`16`** | **`79.5s`** | **`+35.84`** | **`83.6`** | **`19.70` (`31`)** |
| `99` (todos) | `90.7s` | `+29.65` | `74.9` | `16.60` (`22`) |

**Lectura:** **`top_k=8` sí estaba descartando buenas jugadas.** Subir a **`top_k=16`** casi **duplicó** el récord en el NES real (**`19.70` líneas/ep, `max=31`**) sobre el mismo checkpoint de Exp. 16 sin reentrenar, en solo `79.5s` gracias al backbone fusionado. (`top_k=16` superó incluso a `99`, consistente con ruido en `10` eps y/o con que el pre-filtro evita sobreestimaciones puntuales en `V(s'')`).

### 6. Próximos pasos priorizados
- Comparar **`n=1` vs `n=3` (y opcionalmente `n=5`)** en una corrida intermedia (`~400–500` eps, idealmente 2 seeds) con `c=64, te=4, lw=2.0, b=10` y warmup+cosine antes de comprometer una corrida muy larga.
- Evaluar los próximos checkpoints con **`top_k=16`** (o `16` y `99` con más episodios de test para reducir varianza).

## Experimento 17 — Ablación `TD(n)` (`n=1, 3, 5`, `300` eps, `Sim`, eval greedy `20` eps)

**Fecha:** 2026-12-20
**Config:** `arch=resnet`, `channels=64`, `num_blocks=4`, `reward_mode=nes`, `line_weight=2.0`, `loss_beta=10.0`, `train_every=4`, `batch_size=256`, `min_buffer_size=500`, `tau=0.005`, `lr=3e-4 → 3e-5` (warmup 5% + cosine), `eps: 1.0 → 0.02` (35%), `max_pieces=400`, `eval_episodes=20` cada `100` eps, `seed=42`.
**Duración:** `21.2m` total (`463.7s` + `420.4s` + `385.7s`).

| `n_step` | `ep 100` (`lines` / `max`) | `ep 200` (`lines` / `max`) | `ep 300` (`lines` / `max` / `ret`) | `best_eval` | `loss` (`ep 300`) | `q` (`mean/max` `ep 300`) | `updates` |
|---|---|---|---|---|---|---|---|
| **`n=1` (`TD(0)`)** | `2.70` (`7`) | **`4.90` (`10`)** | **`5.15` (`11` / `+5.86`)** | **`5.15`** | **`0.0066`** | **`1.86 / 7.73`** | `2,709` |
| `n=3` | **`3.10`** (`6`) | `2.40` (`5`) | `3.05` (`7` / `+2.08`) | `3.10` | `0.0219` | `-0.36 / 13.60` | `2,443` |
| `n=5` | `2.40` (`6`) | `2.05` (`6`) | `1.90` (`6` / `-0.86`) | `2.40` | `0.0345` | `-1.71 / 6.61` | `2,176` |

- **Conclusión decisiva:** en **Afterstate TD off-policy con replay buffer** (sin *importance sampling*), `n > 1` se degrada monotónicamente por mismatch de política:
  - `n=1` sube de `2.70 → 4.90 → 5.15` con `loss` baja (`0.0066`) y `Q` sano (`1.86 / 7.73`).
  - `n=3` se estanca (`loss` `3.3×` mayor, `max_q` disparado a `13.60` con `mean_q` negativo).
  - `n=5` regresa por completo (`2.40 → 1.90`, `ret` negativo, `loss` `5.2×` mayor).
- **Decisión:** corrida larga lanzada automáticamente con **`n=1` (`TD(0)`)**, `channels=64`, `train_every=4`, `line_weight=2.0`, `loss_beta=10.0`, warmup+cosine, eval periódico greedy y test final 1-ply / 2-ply (`--top-k 16`) sobre `final.pt` y `best.pt` en el NES real.

## Experimento 18 — Corrida larga `AfterstateAgent` (`KataGo ResNet c=64`, `TD(0)`, `lw=2.0`, `b=10`, `te=4`, `1,500` eps, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-Afterstate-resnet-nes-sim-lvl9-20261220T222814Z-{train,test,test-2ply}.jsonl`
**Checkpoints:** `runs/Tetris-Afterstate-resnet-nes-sim-lvl9-20261220T222814Z-{best,final}.pt`
**Config:** `--sim`, `arch=resnet`, `channels=64`, `num_blocks=4` (`397,267` params), `level=9`, `episodes=1500`, `eval_every=100` (`15` eps greedy), `test_episodes=15` *(NES real)*, `max_pieces=500`, `reward_mode=nes`, `line_weight=2.0`, `loss_beta=10.0`, `survival_bonus=0.01`, `game_over=-5.0`, `n_step=1`, `tau=0.005`, `lr=3e-4 → 3e-5` (warmup 5% + cosine), `batch_size=256`, `train_every=4`, `eps: 1.0 → 0.02` (30%), `top_k=16`, `seed=42`.
**Duración:** **`43.10m`** (`2351.2s` train, `55,898` piezas, `4,374` líneas totales, `13,725` updates, **`~23.8 pcs/s`**; `230.8s` test NES real de `final.pt` y `best.pt` en 1-ply y 2-ply `k=16`).

- **Curva de evaluación periódica greedy (`15` eps en `Sim`) + diagnóstico TD:**
  - `ep 100`: `lines=2.27 (max=6)`, `pcs=36.4`, `ret=-0.10` (`ep 151`: `loss=0.0034`, `q=0.26/3.45`, `gn=0.21`)
  - `ep 200`: `lines=3.40 (max=10)`, `pcs=40.3`, `ret=+2.20`
  - `ep 300`: `lines=2.73 (max=7)`, `pcs=37.5`, `ret=+0.91` (`ep 301`: `loss=0.0063`, `q=1.28/5.67`, `gn=0.57`)
  - `ep 400`: `lines=3.47 (max=5)`, `pcs=41.3`, `ret=+2.35` (`ep 451`: `loss=0.0104`, `q=2.49/7.51`, `gn=0.50`)
  - `ep 600`: `lines=5.07 (max=11)`, `pcs=45.2`, `ret=+5.65` (`ep 601`: `loss=0.0160`, `q=3.49/11.31`, `gn=0.71`)
  - **`ep 700` (pico / `best.pt`):** **`lines=5.87 (max=17)`**, **`pcs=47.9`**, **`ret=+7.48`**
  - `ep 800`: **`lines=5.67 (max=17)`**, **`pcs=48.2`**, `ret=+6.88` (`ep 751`: `loss=0.0244`, `q=3.63/13.76`, `gn=0.76`)
  - `ep 900`: `lines=4.33 (max=10)`, `pcs=42.0`, `ret=+4.22` (`ep 901`: `loss=0.0273`, `q=3.59/15.66`, `gn=0.93`)
  - `ep 1000–1300`: caída a `3.40 → 3.60 → 4.27 → 2.73` (`loss` sube `0.0400 → 0.0623`, **`max_q` se dispara a `22.19`**, **`gn` sube a `1.63`**)
  - `ep 1400–1500`: rebote parcial `3.07 → 4.13 (max=16)` al caer `lr` a `3e-5` (`loss=0.0217`, `q=1.54/15.25`, `gn=1.36`)
- **Evaluación greedy en NES real (`15` eps, `seed=1042..1056`):**
  - `final.pt` (1-ply): `ret=+1.94`, `pcs=40.4`, `lines=3.27` (`max=6`)
  - `final.pt` (2-ply, `k=16`): `ret=+14.07`, `pcs=54.1`, `lines=8.80` (`max=19`)
  - **`best.pt` (1-ply):** **`ret=+6.47`**, **`pcs=46.6`**, **`lines=5.40` (`max=11`)** — **nuevo récord en 1-ply NES real** (`+23%` sobre el `4.40` de Exp. 16)
  - **`best.pt` (2-ply, `k=16`):** **`ret=+25.76`**, **`pcs=69.2`**, **`lines=14.27` (`max=28`)**
- **Lecturas clave:**
  1. **`best.pt` elegido por evaluación periódica greedy funcionó perfecto**: rescató el pico real (`5.40` / `14.27` en NES real) frente a `final.pt` (`3.27` / `8.80`).
  2. **Diagnóstico exacto de la degradación post-`ep 700`:** las nuevas métricas `q` y `gn` capturaron el patrón clásico de **sobreestimación off-policy / *deadly triad***: mientras `max_q` estuvo bajo (`~11–13`) y `gn < 0.8`, `eval_lines` subió hasta `5.87`; cuando `max_q` se disparó a `22.19` y `gn` subió a `1.63`, `eval_lines` cayó a `2.73`.
  3. **Siguientes palancas técnicas concretas:**
     - **Aplastar la sobreestimación de `Q` en `TD(0)`**: `Double/Clipped Q` (dos `V` heads/targets tomando `min`), *value target clipping*, o **weight decay / `lr` más bajo** a partir del pico (`1e-4 → 1e-5`).
     - **Evaluación comparativa directa de `best.pt` (Exp. 18) vs `best.pt` (Exp. 16)** en las mismas `15+` seeds con `top_k=16` (Exp. 16 tuvo `19.70` en `10` eps `1042..1051`, distinto set/tamaño que las `15` eps de Exp. 18).
     - **Afterstate PPO** (on-policy, sin *deadly triad*) ahora sí tiene evidencia empírica clara de por qué valdría la pena compararlo contra este `TD(0)`.

### Auditoría de rollouts y clears (Exp. 16 vs Exp. 18, `10` eps greedy en `Sim`, 1-ply)

| Checkpoint | `lines` (avg / min–max) | `pcs` | Clears (`1L/2L/3L/4L`) | `1st hole` | `mid holes` | `bump` | `agg_h` | `max_well` | `holes@death` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Exp 16 best.pt` | `5.20` (`1–11`) | `48.2` | `48 / 2 / 0 / 0` | `1.2` | `20.41` | `12.49` | `93.2` | `1.65` | `41.60` |
| `Exp 18 best.pt` | `6.30` (`2–10`) | `48.9` | `53 / 5 / 0 / 0` | `4.0` | `24.25` | `13.49` | `94.2` | `1.85` | `49.70` |
| `Exp 18 final.pt` | `2.90` (`0–6`) | `39.8` | `27 / 1 / 0 / 0` | `2.5` | `27.79` | `15.47` | `93.5` | `1.91` | `52.30` |

- **Conteo completo en entrenamiento (JSONL):**
  - Exp. 16 (`1,000` eps, `38,132` pcs, `2,849` líneas): `0` triples, `0` tetrises; `8.9%` de episodios con ≥1 doble (`max score/line = 500.0`).
  - Exp. 18 (`1,500` eps, `55,898` pcs, `4,374` líneas): `1` triple (`ep 1036`, `3000` pts), `0` tetrises; `10.0%` de episodios con ≥1 doble. En test NES real: `score/line = 456.6` (1-ply) y `447.0` (2-ply).
- **Lectura:** el premio `+60.0` del Tetris **nunca ocurrió en `94,030` piezas**. El agente maximiza *singles* inmediatos (`+2.0` vs `+0.01`/pieza sobrevivida) y entierra `20–28` huecos desde las primeras `1–4` piezas, impidiendo tanto *lineouts* como pozos para Tetris (`max_well < 2`). Además, la caída entre `Exp 18 best.pt` y `final.pt` coincide con más huecos (`24.25 → 27.79`) y mayor irregularidad (`13.49 → 15.47`).

## Revisión de literatura (pre-Exp. 19)

- **Bitboard + Afterstate PPO (`arXiv:2603.26765`, marzo 2026):** tablero en *bitboards* (`~53×` más rápido que `gym-tetris`) + actor sobre *afterstates* con PPO optimizado. Valida la dirección **Afterstate PPO**.
- **CBMPI (Scherrer, Ghavamzadeh y Gabillon, NeurIPS 2013 / JMLR 2015, `51M` líneas):** confirma que TD clásico sobre funciones de valor diverge/se estanca en Tetris; los récords vienen de salir de la tríada mortal (*off-policy + bootstrapping + aproximación no lineal*) operando en espacio de políticas.
- **StackRabbit (Gregory Cannon):** la función estática guía *playouts* estocásticos profundos sobre los *chance nodes* del RNG real del NES, no busca ser óptima en 1-ply.
- **SZ-Tetris (Szita y Szepesvári, ICML 2010):** benchmark reducido (solo piezas `S`/`Z`) para ablaciones rápidas de estabilidad.
- **Juegos puzzle similares (*2048*, *Dr. Mario*, *Puyo Puyo*):** Expectimax + *afterstates*, *N-tuple/TCL* (Jaśkowski, `arXiv:1604.07257`) y **espejo horizontal** (`fliplr` + `L↔J`, `S↔Z`) como *data augmentation* `2×` gratis para $V(s', \text{next})$.
- **Estabilidad de *value networks*:** *Stop Regressing / HL-Gauss* (Farebrother et al., ICML 2024: cross-entropy sobre bins gaussianos en vez de regresión MSE/Huber), `LayerNorm` en *heads*, *Clipped Double-V*, *weight decay* y *resets* contra pérdida de plasticidad.

## Experimento 19 — `AfterstatePPO` (`KataGo ResNet c=64`, mismo reward `nes`, `40,960` pcs, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-AfterstatePPO-resnet-nes-sim-lvl9-20261220T233838Z-train.jsonl`
**Checkpoints:** `runs/Tetris-AfterstatePPO-resnet-nes-sim-lvl9-20261220T233838Z-{best,final}.pt`
**Config:** `AfterstatePPOAgent` (`497,236` params, `LayerNorm(128)` e init ortogonal en cabezas `actor`/`critic`), `--sim`, `level=9`, mismo reward que Exp. 16 y Exp. 18 (`reward_mode=nes`, `line_weight=2.0`, `survival_bonus=0.01`, `game_over=-5.0`), `total_pieces=40,960` (`40` updates × `1,024` pcs), `update_epochs=2`, `minibatch_size=32`, `lr=3e-4 → 3e-5` (coseno), `ent_coef=0.01`, `clip_coef=0.2`, `gae_lambda=0.95`, `vf_loss_beta=10.0`, `seed=42`.
**Duración:** **`25.40m`** (`1523.9s` train, `1,300` eps, `1,260` líneas en train estocástico, **`~27.0 pcs/s`** — más rápido que Exp. 18).

- **Curva de entrenamiento y evaluación periódica greedy (`15` eps en `Sim`):**

| `upd` | `pcs` | Train `ret` | Train `len` | Train `lines` | `ent` | `kl` | `vl` | `gn` | Eval `lines` (`max`) | `holes` (`1st@`) | `1L/2L/3L/4L` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1` | `1,024` | `-4.74` | `21.7` | `0.02` | `3.09` | `0.0005` | `0.013` | `0.39` | — | — | — |
| `8` | `8,192` | `-4.66` | `25.7` | `0.04` | `2.95` | `0.0154` | `0.006` | `0.76` | `6.60` (`11`) | `20.1` (`1.3`) | `89/5/0/0` |
| `16` | `16,384` | `-4.14` | `29.9` | `0.28` | `2.67` | `0.0119` | `0.022` | `1.04` | `5.47` (`12`) | `14.4` (`1.4`) | `72/5/0/0` |
| `24` | `24,576` | `-2.74` | `33.5` | `0.94` | `2.37` | `0.0080` | `0.074` | `1.40` | `10.00` (`17`) | `12.9` (`1.7`) | `132/9/0/0` |
| `32` | `32,768` | `-0.59` | `38.9` | `1.98` | `1.89` | `0.0081` | `0.124` | `2.20` | `13.13` (**`40`**) | `12.1` (`1.8`) | `170/12/1/0` |
| **`40`** | **`40,960`** | **`+3.47`** | **`45.1`** | **`3.90`** | **`1.61`** | `0.0065` | `0.328` | `3.00` | **`15.47`** (`26`) | **`11.7`** (`2.0`) | `204/14/0/0` |

- **Evaluación greedy en NES real (`15` eps, `seed=1042..1056`, `final.pt` == `best.pt`):**
  - **1-ply:** **`ret=+31.00`**, **`pcs=79.5`**, **`lines=16.07` (`max=33`)**, **`holes=10.8`** (`1st@2.3`), `1L=194, 2L=19, 3L=3, 4L=0` — **`3.0×`** el mejor 1-ply de Exp. 18 (`5.40`) y mejor que su 2-ply (`14.27`).
  - **2-ply (`k=16`, `265.3s`):** **`ret=+117.09`**, **`pcs=168.9`**, **`lines=57.60` (`max=63`)**, **`holes=12.3`** (`1st@2.0`), `1L=738, 2L=60, 3L=2, 4L=0` — **`4.0×`** el mejor 2-ply previo (`14.27`).
- **Corrección durante evaluación:** agregada guarda `0 <= ori < len(PIECE_OFFSETS)` en `TetrisPlacementEnv.get_state()` (`rl/environments/placements.py`) para evitar `IndexError` cuando RAM expone un `ori` fuera de rango en transición/game over.
- **Lectura clave:** **salir de la tríada mortal (*off-policy* → *on-policy* `Afterstate PPO`) con el mismo reward `nes` cambió el régimen por completo**, rompiendo la meseta de `TD(0)` en la mitad de tiempo y sin haber convergido aún (`ent=1.61`, pendiente fuertemente positiva en `upd 40`). El siguiente paso directo es retomar con `--resume` otros `80k–120k` piezas.

## Experimento 20 — `AfterstatePPO` resumido (`+81,920` → `122,880` pcs, mismo reward `nes`, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-AfterstatePPO-resnet-nes-sim-lvl9-20261221T002455Z-{train,test,test-2ply}.jsonl`
**Checkpoints:** `runs/Tetris-AfterstatePPO-resnet-nes-sim-lvl9-20261221T002455Z-{best,final}.pt`
**Config:** `--resume` desde `Exp 19 final.pt` (`prev_updates=40, prev_pieces=40,960`), `--sim`, `level=9`, mismo reward `nes` (`line_weight=2.0`, `survival_bonus=0.01`, `game_over=-5.0`), `+81,920` pcs (`80` updates × `1,024` pcs), `update_epochs=2`, `minibatch_size=32`, `lr=1e-4 → 1e-5` (warmup `5%` + coseno), `ent_coef=0.01`, `clip_coef=0.2`, `gae_lambda=0.95`, `vf_loss_beta=10.0`, `seed=100`.
**Duración:** `50.86m` train (`3051.8s`, `1,375` eps, `14,569` líneas en train estocástico, **`~27.4 pcs/s`**; `1h04m12s` con evals en NES real).

- **Curva de entrenamiento y evaluación periódica greedy (`15` eps en `Sim`, 1-ply):**

| `upd` | `pcs` acum. | Train `ret` | Train `len` | Train `lines` | `ent` | `kl` | `vl` | `gn` | Eval `lines` (`max`) | `holes` (`1st@`) | `1L/2L/3L/4L` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1` | `41,984` | `+2.70` | `44.1` | `3.48` | `1.57` | `0.0073` | `0.402` | `2.92` | — | — | — |
| `10` | `51,200` | `+9.09` | `51.5` | `6.42` | `1.29` | `0.0151` | `0.734` | `3.41` | `22.07` (`45`) | `10.0` (`3.2`) | `220/42/9/0` |
| `20` | `61,440` | `+21.85` | `61.3` | `10.92` | `1.28` | `0.0196` | `1.449` | `4.45` | `33.47` (`57`) | `8.9` (`3.3`) | `294/76/16/2` |
| `30` | `71,680` | `+17.82` | `56.0` | `8.92` | `1.16` | `0.0210` | `2.175` | `6.45` | `49.47` (`83`) | `9.2` (`3.8`) | `368/118/30/12` |
| `40` | `81,920` | `+16.91` | `53.2` | `8.08` | `1.37` | `0.0214` | `1.320` | `10.79` | `70.73` (`136`) | `6.4` (`7.2`) | **`365/177/66/36`** |
| `50` | `92,160` | `+41.27` | `63.0` | `11.78` | `1.31` | `0.0141` | `4.906` | `14.21` | `59.73` (`152`) | `6.5` (`10.1`) | `353/125/63/26` |
| `60` | `102,400` | `+39.89` | `64.6` | `12.76` | `1.14` | `0.0204` | `3.979` | `21.47` | `69.20` (`133`) | **`5.3` (`12.7`)** | `388/165/72/26` |
| `70` | `112,640` | `+55.27` | `81.1` | `20.84` | `1.18` | `0.0073` | `3.794` | `15.07` | **`83.33` (`167`)** | `7.2` (`9.8`) | `487/209/83/24` |
| **`80`** | **`122,880`** | **`+50.54`** | **`74.2`** | **`16.44`** | **`1.03`** | `0.0049` | `6.210` | `23.80` | `76.27` (`157`) | `6.0` (`11.1`) | `446/178/70/33` |

- **Control `Sim` (`seed=1042..1056`, `final.pt`, 1-ply):** `avg=88.20`, `min=34`, **`max=189`** (`[71, 43, 189, 50, 71, 70, 34, 153, 77, 154, 85, 40, 90, 107, 89]`).
- **Bug de evaluación encontrado y corregido en `TetrisPlacementEnv._wait_for_active_piece()` (`rl/environments/placements.py`):**
  - Síntoma: las evaluaciones iniciales en NES real cortaban casi todas cerca de `56–67` líneas (`15/15` en `2-ply` entre `56–61` líneas), incluso con `ram[0x0058]=0` y filas `0..10` completamente vacías.
  - Pista previa al trazo de RAM: en `ep=12` (`pcs=149, lines=57`) solo quedaban `149×4 − 57×10 = 26` celdas (`<3` filas) al momento del supuesto *game over*, y en `seed=1042` (`157` piezas) **`155/156`** colocaciones fueron exactas.
  - Causa raíz (traza RAM): tras un *line clear* (`ps=4`), NES Tetris pone `play_state=1` (`0x0048`) y el nuevo `ori` (`0x0042`) **antes** de resetear `(x, y)` (`0x0060`, `0x0061`) a `(5, 0)` (p. ej. `w[15] x=8 y=10 ori=8 ps=1`). `_wait_for_active_piece()` retornaba antes de tiempo, el BFS detectaba colisión contra los bloques recién fijados, devolvía `[]` y `step()` marcaba falso *game over*.
  - Fix: esperar `play_state == 1 and x == 5 and y <= 1 and 0 <= ori < len(PIECE_OFFSETS)`. Solo afectaba evaluación en NES real (Exp. 15–20 entrenaron `100%` en `SimTetrisPlacementEnv`).
- **Evaluación greedy en NES real (`15` eps, `seed=1100..1114`):**
  - *Antes del fix (truncado artificialmente):*
    - `final.pt` 1-ply: `ret=+248.06`, `pcs=172.5`, `lines=57.40 (max=66)`, `holes=4.4`, `1L=340, 2L=135, 3L=45, 4L=29`.
    - `final.pt` 2-ply (`k=16`): `ret=+127.97`, `pcs=156.7`, `lines=58.67 (max=61)`, `holes=3.2`, `1L=608, 2L=121, 3L=10, 4L=0`.
    - `best.pt` 1-ply: `ret=+195.56`, `pcs=162.5`, `lines=51.53 (max=67)`, `holes=5.9`, `1L=302, 2L=131, 3L=47, 4L=17`.
    - `best.pt` 2-ply (`k=16`): `ret=+129.83`, `pcs=156.1`, `lines=58.47 (max=63)`, `holes=3.8`, `1L=637, 2L=103, 3L=10, 4L=1`.
  - *Después del fix:*
    - **`final.pt` 1-ply (`177.1s`):** **`ret=+341.24`**, **`pcs=244.3`**, **`lines=82.67 (max=161)`**, **`holes=5.7` (`1st@4.4`)**, **`1L=476, 2L=211, 3L=66, 4L=36`** (**`2.4` Tetrises/ep en NES real**, alineado 1:1 con `Sim`).
    - **Render en vivo (`seed=1106`, `40s`, 1-ply):** `lines=161` (**llega a nivel `16`**), `pcs=434`, `score=160,500`, `ret=+727.34`, `1L=54, 2L=31, 3L=7, 4L=6`.
    - **`final.pt` 2-ply (`k=16`, `837.0s`):** **`ret=+458.13`**, **`pcs=500.0` (`15/15` truncados en `max_pieces=500`, `0` game overs)**, **`lines=196.07` (`max=199`, ~nivel `19`)**, **`holes=3.1` (`1st@1.8`)**, `1L=2001, 2L=397, 3L=46, 4L=2` (`0.392 lines/piece`, `98%` del máximo teórico `0.400`).
    - **Render en vivo 2-ply (`seed=1100`, `1m23s`, `max_pieces=500`):** `lines=197`, `pcs=500`, `score=120,125`, `ret=+448.00`, `1L=144, 2L=22, 3L=3, 4L=0` *(menos agresivo que 1-ply, muy seguro y sí *downstackea*).*
- **Observaciones visuales (render `seed=1106`):**
  1. **Sesgo a construir sobre huecos / no *downstackear*:** con `reward_mode="nes"` (`+60` Tetris vs `+2` single), prefiere seguir apilando encima de burbujas en vez de limpiar el tablero hasta quedar atrapado.
  2. **Gravedad real vs `FrameSkip` en nivel `16+`:** `TetrisPlacementEnv` fija `_max_moves_per_drop` en `level=9` (`3` moves/drop, `frame_skip=2` + `tap_release`). A partir de `100` líneas el NES real acelera hasta `level 16` (`3` frames/fila → `1` move/drop efectivo), por lo que en `16+` el BFS y `Sim` ya sobreestiman las jugadas alcanzables.
- **Lecturas clave:**
  1. **El reward `nes` sí funciona sin *shaping* manual:** con `Afterstate PPO`, el agente descubrió Tetrises solo (`0 → 2 → 12 → 36` en 15 eps) y redujo `holes` de `24.25` (Exp. 18) a `5.7` (Exp. 20), logrando *lineouts* de hasta **`161` líneas en NES real** (`189` en `Sim`).
  2. **Por qué `2-ply` perdió los Tetrises (`29 → 0` antes del fix):** `select_placement_2ply` evalúa las hojas con el **crítico `V(s'')`**, que todavía tiene error alto por la escala del `+60` (`vl=6.21`, `gn=23.80`) y prefiere *burns* seguros (`1L=608`, `holes=3.2`).
  3. **Siguientes palancas concretas:** (a) estabilizar la escala del crítico (`HL-Gauss` o `vf_loss_beta` mayor / normalización de retornos) para que `V(s'')` aprenda bien los Tetrises y `gn` no suba a `23.8`; (b) re-evaluar `2-ply` puntuando hojas con el **actor** (o mezcla actor+crítico) una vez calibrado `V`.

## Cambios pre-Experimento 21 (`level=18`, gravedad dinámica, `frame_skip=1` y `HL-Gauss`)

- **`rl/environments/placements.py`:**
  - `nes_level_for_lines(start_level, lines)` implementado con transiciones NTSC exactas (`9→10@100`, `15→16@100`, `18→19@130`, `28→29@230`).
  - `SimTetrisPlacementEnv` y `TetrisPlacementEnv` actualizan `_max_moves_per_drop` dinámicamente según el nivel real (`ram[0x0044]` en NES real) y lo devuelven en `info["max_moves_per_drop"]` / `info["current_level"]`.
  - `TetrisPlacementEnv` pasó de `frame_skip=2` + `tap_release=True` a **`frame_skip=1`** con *press/release* explícito en `_step_nes()` (límites de bucle `120` y `600`). Verificado en NES real `level=18`: `13/14` colocaciones exactas (`14` fue muerte).
- **`rl/agents/afterstate_ppo_agent.py`:**
  - Agregado `--critic-mode hl_gauss` (`61` bins en `[-10.0, 300.0]`, proyección gaussiana exacta con `torch.special.erf` y pérdida cross-entropy; `smooth_l1` sigue como default compatible con checkpoints Exp. 19–20).
  - Inicialización de `critic_out.bias` centrada en `0.0` (evita arrancar en el punto medio `145.0` de `[-10, 300]`; verificado `V` inicial `0.083 / 0.071`).
  - Verificación `HL-Gauss`: `[-5, 0, 15, 60, 150, 290] → [-4.19, 0.05, 15.0, 60.0, 150.0, 289.95]`.
- **`train_afterstate_ppo.py`:** `--max-pieces` subido a **`1000`**, expuestos `--critic-mode`, `--hl-num-bins`, `--hl-v-min`, `--hl-v-max`, y `eval_episodes` usando `info["max_moves_per_drop"]` dinámico en `2-ply`.
- **Verificación:** `ruff format --check`, `ruff check` y `ty check` sin errores en los 3 archivos; compatibilidad retroactiva de carga con `Exp 20 final.pt` (`smooth_l1`) OK.

## Experimento 21 — `AfterstatePPO` (`level=18`, `HL-Gauss`, `max_pieces=1000`, `81,920` pcs, `mps`)

**Fecha:** 2026-12-20
**Logs:** `runs/Tetris-AfterstatePPO-resnet-nes-sim-lvl18-20261221T023020Z-train.jsonl`
**Checkpoints:** `runs/Tetris-AfterstatePPO-resnet-nes-sim-lvl18-20261221T023020Z-{best,final}.pt`
**Config:** `--sim --level 18 --critic-mode hl_gauss --max-pieces 1000 --total-pieces 81920 --rollout-pieces 1024 --update-epochs 2 --minibatch-size 32 --lr 3e-4 --lr-end 3e-5 --lr-warmup-frac 0.05 --eval-every 10 --eval-episodes 15 --test-episodes 15 --two-ply-test --top-k 16 --device mps --seed 42` (`504,976` params, `80` updates, `reward_mode=nes`).
**Duración:** `48.77m` train (`2926.0s`, `1,819` eps, `12,388` líneas en train estocástico, **`~28.4–30.6 pcs/s`**). *(La eval automática `2-ply` se canceló a los `25m24s` porque las partidas no morían antes de `1,000` piezas, y se re-corrió en `5` eps con log por episodio).*

- **Curva de entrenamiento y evaluación periódica greedy (`15` eps en `Sim`, `level=18` dinámico):**

| `upd` | `pcs` | Train `ret` | Train `len` | Train `lines` | `ent` | `kl` | `vl` | `gn` | `v` / `max_ret` | Eval `lines` (`max`) | `holes` (`1st@`) | `1L/2L/3L/4L` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1` | `1,024` | `-4.72` | `20.2` | `0.04` | `2.94` | `0.0000` | `1.260` | `1.00` | `-0.45 / 0.6` | — | — | — |
| `8` | `8,192` | `-4.60` | `23.9` | `0.08` | `2.86` | `0.0126` | `1.037` | `0.49` | `-3.41 / -0.1` | `6.80` (`11`) *(`upd 10`)* | `11.4` (`1.9`) | `98/2/0/0` |
| `16` | `16,384` | `-4.21` | `27.1` | `0.26` | `2.59` | `0.0188` | `1.065` | `1.13` | `-3.17 / 1.7` | `14.13` (`33`) *(`upd 20`)* | `10.2` (`3.5`) | `194/9/0/0` |
| `24` | `24,576` | `-0.67` | `34.7` | `1.96` | `1.99` | `0.0297` | `1.183` | `1.87` | `-1.51 / 6.2` | `20.73` (`35`) *(`upd 30`)* | `9.0` (`3.0`) | `270/16/3/0` |
| `40` | `40,960` | `+12.55` | `51.3` | `7.48` | `1.31` | `0.0232` | `1.547` | `2.54` | `5.37 / 28.0` | `25.53` (`49`) | `7.5` (`6.4`) | `266/47/5/2` |
| `48` | `49,152` | `+41.69` | `77.0` | `17.76` | `0.92` | `0.0198` | `2.161` | `3.18` | `14.67 / 86.7` | `43.07` (`67`) *(`upd 50`)* | `7.2` (`5.3`) | `384/106/14/2` |
| `64` | `65,536` | `+64.35` | `94.8` | `25.60` | `0.77` | `0.0126` | `2.340` | `4.03` | `23.28 / 111.1` | `75.33` (`183`) *(`upd 60`)* | `6.3` (`6.0`) | `633/181/33/9` |
| `72` | `73,728` | `+101.99` | `120.8` | `36.04` | `0.73` | `0.0067` | `2.588` | `4.11` | `29.95 / 103.5` | `71.40` (`128`) *(`upd 70`)* | `5.5` (`6.9`) | `545/189/36/10` |
| **`80`** | **`81,920`** | **`+102.17`** | **`115.1`** | **`32.92`** | `0.79` | `0.0053` | **`2.240`** | **`4.82`** | **`30.21 / 103.0`** | **`83.67` (`169`)** | `5.9` (`6.7`) | **`620/194/49/25`** |

- **Evaluación greedy en NES real (`level=18`, `frame_skip=1`, gravedad dinámica, `final.pt` == `best.pt`):**
  - **1-ply (`15` eps):** **`ret=+269.37`**, **`pcs=230.5`**, **`lines=78.07` (`max=147`, supera `level 19`)**, **`holes=5.0` (`1st@8.2`)**, **`1L=588, 2L=194, 3L=33, 4L=24`**.
  - **2-ply (`k=16`, `5` eps, `seed=1042..1046`, `max_pieces=1000`, `9m26s`):**
    - **`5/5` partidas truncadas en `1,000` piezas (`0` game overs)**, llegando todas a **`level 45`**.
    - Promedio: **`lines=398.0` (`397–399`, `0.398 lines/piece`, `99.5%` del máximo teórico `0.400`)**, **`score=503,867` (`497,819–516,713`)**, **`ret=+887.80`**.
    - Clears totales (`5,000` pcs): `1L=1,413, 2L=265, 3L=16, 4L=0` (`~8.9 pcs/s`).
    - Desglose por episodio (por esto se canceló `task-312` a los `25m24s` al correr `15` eps sin morir):
      - `ep 0`: `399` líneas, `lvl 45`, `504,634` pts, `ret=+889.00`, `1L=282 / 2L=54 / 3L=3 / 4L=0` (`110.6s`, `9.0 pcs/s`)
      - `ep 1`: `398` líneas, `lvl 45`, `497,819` pts, `ret=+872.00`, `1L=281 / 2L=57 / 3L=1 / 4L=0` (`114.0s`, `8.8 pcs/s`)
      - `ep 2`: `398` líneas, `lvl 45`, `500,027` pts, `ret=+881.00`, `1L=278 / 2L=57 / 3L=2 / 4L=0` (`119.0s`, `8.4 pcs/s`)
      - `ep 3`: `398` líneas, `lvl 45`, `516,713` pts, `ret=+914.00`, `1L=273 / 2L=54 / 3L=6 / 4L=0` (`111.8s`, `8.9 pcs/s`)
      - `ep 4`: `397` líneas, `lvl 45`, `500,140` pts, `ret=+883.00`, `1L=299 / 2L=43 / 3L=4 / 4L=0` (`107.0s`, `9.3 pcs/s`)
- **Lecturas clave:**
  1. **`HL-Gauss` estabilizó por completo el entrenamiento:** `gn` se mantuvo en **`0.49–4.82`** (vs `23.80` en Exp. 20; con `max_ret ≈ +86`, `max_grad_norm=1.0` recortaba el paso a `~4%` en Exp. 20 frente a `~31%` aquí) y `vl` acotado en `1.04–2.59` aun con `max_ret = 111.1`, duplicando el retorno de entrenamiento frente a Exp. 20 con `1/3` menos piezas y al doble de gravedad (`level=18`).
  2. **`2-ply` se volvió una máquina de *lineout* perfecta (`5/5` a `level 45` / `500k+` pts):** sobrevive la *killscreen* `level 29+` sin morir, pero sigue eligiendo puro *burn* (`4L=0`) mientras **`1-ply` (actor)** mete **`24` Tetrises en 15 eps** a velocidad `18`.
  3. **Próximo paso si queremos *score* / Tetrises en `2-ply`:** probar mezcla de `actor + critic` en las hojas de `2-ply` (o seguir entrenando `Exp 21` con `--resume` y/o mayor `line_weight` para Tetrises en `level 18–29`).

## Cambios pre-Experimento 22 (métricas de eficiencia/stacking, `nes_score` y `HL-Gauss` desbloqueado)

- **`rl/environments/placements.py`:**
  - Agregado `reward_mode="nes_score"` en `compute_line_reward(..., level=...)`: usa el puntaje real de NES escalado por `1/1000` (`line_weight * _NES_LINE_SCORES[d_lines] * (level + 1) / 1000.0`). En `level=18`: `1L=+0.76`, `2L=+1.90`, `3L=+5.70`, `4L=+22.80`; en `level=29`: `4L=+36.00`.
  - `TetrisPlacementEnv.step()` y `SimTetrisPlacementEnv.step()` pasan el nivel previo (`prev_level`) a `compute_line_reward()`, manteniendo consistencia 1:1 con `info["score"]`.
- **`rl/agents/afterstate_ppo_agent.py`:**
  - `_immediate_reward()`, `select_placement()` y `select_placement_2ply()` aceptan `current_level` para alinear `value_before` e `imm1`/`imm2` con `nes_score` (retrocompatible con checkpoints y modos previos).
- **`train_afterstate_ppo.py`:**
  - Nuevas métricas en `eval_episodes()` y JSONL: `avg_score`, `max_score`, `tetris_rate` (`4 * n4 / total_lines`), `pts_per_line`, `score_at_130` (`lvl 18→19`), `score_at_230` (`lvl 28→29`), `avg_well_depth` y `right_well_rate` (fracción de pasos con pozo principal en col 9 y profundidad `>= 2`).
  - Agregado `--best-metric {score,reward,lines}` (default `score`) para seleccionar `best.pt` por eficiencia/puntaje en lugar de solo líneas *burneadas*, y `--two-ply-episodes` (default `5`) para evitar evaluaciones `2-ply` de 25+ min cuando las partidas llegan a `max_pieces=1000`.
- **Verificación:** `ruff format`, `ruff check`, `ty check`, tests matemáticos de `nes_score` / `HL-Gauss` (`101` bins en `[-10, 600]`) y carga retroactiva de `Exp. 21 final.pt` (`3` eps `Sim`, 1-ply: `score=89,427`, `tr=7.8%`, `pts/L=1,302`, `well=1.72`, `R=2%`).

## Experimento 22 — `AfterstatePPO` (`level=18`, `nes_score`, `HL-Gauss 101 bins [-10, 600]`, `best_metric=score`, `81,920` pcs, `mps`)

**Fecha:** 2026-12-25
**Logs:** `runs/Tetris-AfterstatePPO-resnet-nes_score-sim-lvl18-20261225T075700Z-{train,test,test-2ply}.jsonl`
**Checkpoints:** `runs/Tetris-AfterstatePPO-resnet-nes_score-sim-lvl18-20261225T075700Z-{best,final}.pt`
**Config:** `--sim --level 18 --reward-mode nes_score --line-weight 1.0 --critic-mode hl_gauss --hl-num-bins 101 --hl-v-min -10.0 --hl-v-max 600.0 --best-metric score --max-pieces 1000 --total-pieces 81920 --rollout-pieces 1024 --update-epochs 2 --minibatch-size 32 --lr 3e-4 --lr-end 3e-5 --lr-warmup-frac 0.05 --eval-every 10 --eval-episodes 15 --test-episodes 10 --two-ply-test --two-ply-episodes 5 --top-k 16 --device mps --seed 42` (`510,136` params, `80` updates).
**Duración:** `57m40s` totales (`46.68m` train, `1,791` eps, `12,234` líneas en train estocástico, **`~29.6 pcs/s`**; `11.0m` test NES real).

- **Curva de evaluación periódica greedy (`15` eps en `Sim`, `level=18` dinámico):**

| `upd` | `pcs` | Train `lines` | `ent` | `vl` | `gn` | `v / max_ret` | Eval `score` (`max`) | `lines` (`max`) | `tr` | `pts/L` | `holes` | `well` (`R%`) | `1L/2L/3L/4L` |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `10` | `10,240` | `0.04` *(`u8`)* | `2.75` | `0.977` | `0.74` | `-2.90 / -2.3` | `4,661` (`10,640`) | `5.87` (`13`) | `0.0%` | `795` | `15.4` | `1.73` (`8%`) | `72/8/0/0` |
| `20` | `20,480` | `0.18` *(`u16`)* | `2.50` | `0.991` | `1.04` | `-2.74 / -1.7` | `7,093` (`17,860`) | `9.07` (`23`) | `0.0%` | `782` | `10.4` | `1.23` (`9%`) | `120/8/0/0` |
| `30` | `30,720` | `1.54` *(`u24`)* | `1.84` | `1.026` | `1.46` | `-2.30 / 0.6` | `13,680` (`21,660`) | `17.20` (`27`) | `0.0%` | `795` | `10.1` | `1.27` (`11%`) | `210/24/0/0` |
| `40` | `40,960` | `11.06` | `1.10` | `1.191` | `2.13` | `1.72 / 9.1` | `28,171` (`68,400`) | `26.60` (`56`) | `4.0%` | `1,059` | `7.9` | `1.37` (`18%`) | `261/52/6/4` |
| `50` | `51,200` | `14.78` *(`u48`)* | `0.83` | `1.253` | `2.02` | `3.61 / 10.2` | `32,857` (`90,060`) | `33.27` (`74`) | `1.6%` | `988` | `7.5` | `1.41` (`19%`) | `296/78/13/2` |
| `60` | `61,440` | `19.20` *(`u56`)* | `0.76` | `1.369` | `2.42` | `6.32 / 32.6` | `38,355` (`54,340`) | `40.07` (`60`) | `1.3%` | `957` | `7.7` | `1.45` (`20%`) | `387/82/14/2` |
| `70` | `71,680` | `22.54` *(`u64`)* | `0.77` | `1.495` | `2.35` | `7.20 / 37.3` | `41,395` (`72,580`) | `42.00` (`71`) | `1.3%` | `986` | `7.6` | `1.45` (`19%`) | `352/108/18/2` |
| **`80`** | **`81,920`** | **`30.86`** | **`0.65`** | **`1.575`** | **`3.30`** | **`10.44 / 39.5`** | **`62,168` (`142,500`)** | **`58.27` (`116`)** | `2.7%` | `1,067` | `7.4` | **`1.56` (`23%`)** | `467/151/27/6` |

- **Evaluación greedy en NES real (`level=18`, `frame_skip=1`, gravedad dinámica, `final.pt` == `best.pt`):**
  - **1-ply (`10` eps):** **`score=72,027` (`max=222,545`)**, **`tr=8.1%`**, **`pts/L=1,326`**, `ret=+67.83`, `pcs=170.6`, `lines=54.30` (`max=136`), `holes=6.4` (`1st@2.7`), **`well=1.77` (`R=24%`)**, `1L=268, 2L=96, 3L=13, 4L=11`, `s@130=217,667` (`1/10`).
  - **2-ply (`k=16`, `5` eps):** **`score=184,519` (`max=236,244`)**, **`tr=0.0%`**, **`pts/L=956`**, `ret=+181.46`, `pcs=516.4`, `lines=193.00` (`max=236`), `holes=7.8` (`1st@3.4`), `well=1.22` (`R=10%`), `1L=615, 2L=160, 3L=10, 4L=0`, `s@130=113,680` (`4/5`), `s@230=224,664` (`2/5`).
- **Lecturas clave:**
  1. **Pozo derecho emergente en 1-ply (`R: 8% → 24%`):** a diferencia de `Exp. 21` (`R=2%` en muestra `Sim`), el actor sí empezó a preferir pozo en columna 9 y sacó **`pts/L=1,326`** (`s@130=217,667` en 1-ply vs `113,680` en 2-ply).
  2. **Hipótesis refutada sobre `hl_v_max` en `2-ply`:** `max_ret` llegó solo a `39.5` (lejos de `600`, cero saturación de `HL-Gauss`), pero **`2-ply` siguió sacando `4L=0` (`tr=0.0%`, `pts/L=956`)**. La causa no era el techo de `HL-Gauss`, sino que `2-ply` evalúa hojas solo con `V(s'')` (entrenado sobre rollouts estocásticos con `tr < 3%` donde apilar alto tiene mayor varianza/riesgo) + el `+0.76` inmediato de *burnear* en `imm1`/`imm2`.
  3. **Escala de reward vs presupuesto:** al bajar la escala de líneas `~2.6×` (`4L: 60 → 22.8`, `1L: 2.0 → 0.76`) manteniendo `game_over=-5.0`, aprendió más lento que `Exp. 21` en `81.9k` pcs (`54.3` vs `78.1` líneas 1-ply; `193` vs `398` en 2-ply), aunque terminó en subida fuerte (`41k → 62k` en los últimos 10 updates).
  4. **Siguiente palanca directa:** (a) en `2-ply`, incorporar el **actor** (o mezcla `actor + critic`) en la evaluación de hojas para no destruir los Tetrises que el actor ya aprende; (b) condicionar la red a `current_level` / `max_moves_per_drop` y reducir la recompensa de `1L` (o entrenar más largo con `--resume` + menor `ent_coef`) para empujar el `tetris_rate` por encima de `30–50%+`.

### Plan trazable post-Exp. 22 (1 variable a la vez, eficiencia medida por tiempo de reloj)

1. **Exp. 22b (~3 min, sin reentrenar):** Ablación de `2-ply` estilo Gumbel en la raíz (`logits1 + α · norm(Q_2ply)`) sobre checkpoints congelados de `Exp. 21` y `Exp. 22`. *(Descartado `2-ply` dentro del loop de train por costar `~5–8×` más tiempo de reloj).*
2. **Fix de fidelidad del BFS a 30 Hz exactos:** modelar `gravity_frames` + `release_cooldown` de 1 bit (`1.5` mov/fila en `lvl 18`, `1.0` en `19–28`, `0.5` en `29+`) y verificar contra NES real.
3. **Exp. 23 (~48 min, mismo presupuesto `82k` pcs que Exp. 21–22):** inputs observables `(level, 1 / gravity_frames)` + episodios mixtos (`70% lvl 18 max_lines=230` + `30% lvl 29 max_lines=150`) sobre el BFS exacto.
4. **Exp. 24 (corrida larga `~2h`):** solo sobre la configuración ganadora por minuto de entrenamiento.

## Experimento 22b — Ablación `2-ply` estilo Gumbel en la raíz (`z(Q_2ply) + pw · log π(a1)`, sin reentrenar)

**Fecha:** 2026-12-25
**Checkpoint:** `Exp. 22 final.pt` (`nes_score`, `101` bins `[-10, 600]`, congelado)
**Config:** `SimTetrisPlacementEnv`, `level=18`, `3` eps (`seeds 1042..1044`), `max_pieces=350`, `top_k=16`, `mps` (`3m50s` total).

| Modo | Tiempo | Score avg (`max`) | `tr` | `pts/L` | Líneas (`max`) | `pcs` | `holes` | `well` (`R%`) | `1L/2L/3L/4L` | `s@130` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `1-ply` (actor) | `4.0s` | `31,287` (`57,380`) | `0.0%` | `902` | `34.7` (`64`) | `123.0` | `8.1` | `1.58` (`19%`) | `56/21/2/0` | — |
| `2-ply pw=0.0` *(solo `V`)* | `67.7s` | `122,467` (`135,360`) | `1.0%` | `923` | **`132.7`** (`136`) | **`350.0`** | **`3.9`** | `1.18` (`7%`) | `233/73/5/1` | `120,333` `(3)` |
| `2-ply pw=0.5` | `64.3s` | `129,453` (`152,380`) | `1.0%` | `1,004` | `129.0` (`129`) | `350.0` | `7.6` | `1.51` (`25%`) | `201/70/14/1` | — |
| **`2-ply pw=1.0`** | `55.1s` | **`144,527` (`191,900`)** | **`7.5%`** | **`1,351`** | `107.0` (`130`) | `300.0` | `6.7` | **`1.63` (`29%`)** | **`148/52/15/6`** | **`191,900`** `(1)` |
| `2-ply pw=2.0` | `32.7s` | `57,773` (`128,860`) | `0.0%` | `963` | `60.0` (`131`) | `182.3` | `8.2` | `1.62` (`26%`) | `93/33/7/0` | `128,060` `(1)` |

- **Lecturas clave:**
  1. **Hipótesis validada sin reentrenar:** el *prior* del actor en la raíz (`pw=1.0`) mostró una curva en U invertida clara: frente a `pw=0.0`, multiplicó `tr` **`7.5×`** (`1.0% → 7.5%`, `4L: 1 → 6`, `3L: 5 → 15`), subió **`pts/L` `+46%`** (`923 → 1,351`), **`R%` `4×`** (`7% → 29%`), **`s@130` `+59%`** (`120k → 192k`) y **`score` `+18%`** (`122k → 145k`).
  2. Con `pw=2.0` domina el actor y pierde la red de seguridad de `V` (`pcs: 350 → 182`). El punto dulce está alrededor de **`pw=0.8–1.0`**.
  3. **`2-ply` no resuelve por sí solo un actor todavía joven (`82k` pcs):** mejora claramente el *stacking* y el score, pero llevar `tr` a `40–70%+` requiere mejorar la red base y el objetivo de entrenamiento (`Exp. 23`).

## Fix de fidelidad del BFS a 30 Hz exactos (pre-Experimento 23)

- **Problema medido en NES real:** con `max_moves_per_drop = max(1, gravity_frames // 2)`, el test adversarial (colocación más lejana al centro en cada pieza) acertaba `15/15` en `lvl 18`/`19` pero caía a **`7/15` (`46.7%`) en `lvl 29`** (el BFS asumía `1.0` mov/fila en *killscreen* cuando el techo físico a 30 Hz es `0.5` mov/fila, y truncaba `lvl 18` de `1.5` a `1.0`).
- **Solución implementada (`rl/environments/placements.py`, `rl/agents/afterstate_ppo_agent.py`, `train_afterstate_ppo.py`):**
  - `enumerate_placements(..., gravity_frames=...)` reemplazó el contador entero por búsqueda con reloj de frames exacto (`heapq`, `start_t=1`, `nt = t + 2` por tap/rotación a 30 Hz, `nt_drop = max(row_end, t)` arrastrando el frame de *release* entre filas, margen de `1` frame en la fila de *lock*).
  - `TetrisPlacementEnv`, `SimTetrisPlacementEnv` y `select_placement_2ply` propagan `gravity_frames` dinámicamente con el nivel real. En `TetrisPlacementEnv.step()`, los waypoints intermedios antes de un *tuck/spin* usan `_ACT_NOOP` (sin *soft-drop lock*) y un contador observable `frames_on_row` adelanta `eff_y = y + 1` justo antes del tick de gravedad para compensar el 1 frame de latencia de input del NES.
- **Verificación en NES real (`frame_skip=1`):**
  - Test adversarial extremo (1 seed): **`lvl 9`: `18/18` (`100%`), `lvl 18`: `25/25` (`100%`), `lvl 19`: `25/25` (`100%`), `lvl 29`: `24/24` (`100%`, vs `46.7%` previo)** — **`92/92` (`100.0%`)**.
  - Batería ampliada multi-seed (`3` seeds × `3` estrategias: `random`, `farthest`, `most_wps`): **`lvl 9`: `246/246`, `lvl 18`: `222/222`, `lvl 19`: `216/216`, `lvl 29`: `195/195`** — **`879/879` (`100.00%`)**.
  - Rollout de política real (`Exp. 22 final.pt`, `60` piezas): **`lvl 18`: `60/60` (`100.0%`)**, **`lvl 29`: `60/60` (`100.0%`)**.
  - **Impacto retroactivo sobre Exp. 21–22:** antes de este fix, `Sim` y el BFS asumían `1.0` mov/fila en `lvl 29+` (el doble del techo real de `0.5` a 30 Hz, haciendo *killscreen* artificialmente fácil en `Exp. 21` `2-ply`) y truncaban `lvl 18` a `1.0` en vez de `1.5` (restringiendo *tucks* reales).
  - Latencia del BFS: `1.055 ms/call` en `lvl 18` (`~3%` del tiempo de train `1-ply`).
  - **Detalle de la depuración (sesión `13`):**
    - Paso intermedio (`_ACT_DOWN` → `_ACT_NOOP` antes de *tucks*): subió `lvl 9`/`19` a `100%`, `lvl 18` de `23/25 → 24/25`, y dejó `lvl 29` en `19/23` (`82.6%`).
    - Traza de 6 frames en `lvl 29` que destapó el *1-frame input latency* del NES: `f=1` envía `A` en `y=1`, recién se refleja en `f=3` (`y=3`); `LEFT` enviado en `f=3` se ejecuta en `y=4` y se bloquea en `(5, 4, 3)`. Adelantar con `frames_on_row` cerró el **`100.0%`**.
    - Efecto asimétrico previo: en **`lvl 18`** el bug era *peor* que el NES real (truncaba `1.5 → 1.0` mov/fila, `-33%`); en **`lvl 29+`** lo hacía *artificialmente fácil* en `Sim` (`0.5 → 1.0`, `2×`).
  - `ruff format`, `ruff check` y `ty check`: sin errores.

## Perfilado negativo de `2-ply` (post-Exp. 22b, sesión `13`)

Medido en `mps` con `top_k=16` (`~370` tableros hoja por pieza):

| Optimización / componente | Medición | Conclusión |
| --- | --- | --- |
| Deduplicación (`b.tobytes()`) | `0.25 ms` (`370.1 → 370.0`) | **`0.0%` duplicados**: con 1-reroll, `p1 ≠ p2` el `98%` del tiempo |
| `BFS` (`16` llamadas Python) | `9.96 ms` (`~17%`) | Por ley de Amdahl, bajarlo a `0 ms` solo gana `1.17×` |
| `encode_boards` (`fp32`, MPS) | **`53.54 ms` (`~82%`)** | Cuello de botella real; `fp16` autocast empeora a **`58.12 ms`** |
| `critic_head` (`×7` piezas) | `3.87 ms` (`~6%`) | Despreciable |
| Batching `5×` / `10×` | `1.19×` / `1.24×` | MPS ya está `~85%` saturado con `370` tableros |
| `fp8` | — | Apple Silicon no tiene hardware/kernels `Conv2d` `fp8` en PyTorch `mps` |

## Experimento 23 — `AfterstatePPO` (`level-features`, episodios mixtos `lvl 18` + `lvl 29`, BFS 30 Hz exacto, `81,920` pcs, `mps`)

**Fecha:** 2026-12-25
**Logs:** `runs/Tetris-AfterstatePPO-resnet-nes_score-lvlfeat-mixks-sim-lvl18-20261225T162303Z-{train,test,test-2ply}.jsonl`
**Checkpoints:** `runs/Tetris-AfterstatePPO-resnet-nes_score-lvlfeat-mixks-sim-lvl18-20261225T162303Z-{best,final}.pt`
**Config:** mismo presupuesto de `81,920` pcs que `Exp. 22` (`80 × 1024`), `reward_mode=nes_score`, `HL-Gauss(101 bins, [-10, 600])`, `best_metric=score`, BFS 30 Hz exacto, `--level-features` (`min(level, 29)/29.0` y `1.0/gravity_frames(level)`, `+512` params → `510,648` totales), episodios mixtos (**`70%` `lvl 18` con `max_lines=230` + `30%` `lvl 29` con `max_lines=150`**), evaluación real en `lvl 18` (`10` eps 1-ply + `5` eps 2-ply `k=16, pw=1.0`) y `lvl 29` (`10` eps 1-ply).
**Duración:** `1h1m2s` totales (`49.37m` train, `2,088` eps, `8,926` líneas en train estocástico, **`~28.0 pcs/s`**; `11.6m` test NES real).

- **Curva de evaluación periódica greedy (`15` eps en `Sim`, `lvl 18`, BFS 30 Hz):**

| `upd` | `pcs` | Train `lines` | `ent` | `vl` | `gn` | `v / max_ret` | Eval `score` (`max`) | `lines` (`max`) | `tr` | `pts/L` | `holes` | `well` (`R%`) | `1L/2L/3L/4L` |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `10` | `10,240` | `0.04` *(`u8`)* | `2.88` | `0.974` | `0.66` | `-2.95 / -2.5` | `8,816` (`15,960`) | `11.13` (`21`) | `0.0%` | `792` | `13.7` | `1.21` (`13%`) | `139/14/0/0` |
| `20` | `20,480` | `0.22` *(`u16`)* | `2.56` | `0.992` | `1.07` | `-2.75 / -2.1` | `4,459` (`8,740`) | `5.33` (`11`) | `0.0%` | `836` | `12.1` | `1.42` (`25%`) | `63/7/1/0` |
| `30` | `30,720` | `0.44` *(`u24`)* | `2.23` | `1.006` | `1.43` | `-2.58 / -0.9` | `11,349` (`20,140`) | `13.20` (`23`) | `0.0%` | `860` | `13.0` | `1.54` (`28%`) | `139/25/3/0` |
| `40` | `40,960` | `4.70` | `1.24` | `1.119` | `1.89` | `-0.68 / 5.0` | `17,125` (`33,060`) | `19.33` (`36`) | `0.0%` | `886` | `9.7` | `1.27` (`18%`) | `173/51/5/0` |
| `50` | `51,200` | `7.74` *(`u48`)* | `1.20` | `1.286` | `1.93` | `1.00 / 28.9` | `39,013` (`86,260`) | `40.93` (`97`) | `0.7%` | `953` | `9.6` | `1.43` (`25%`) | `360/98/18/1` |
| `60` | `61,440` | `9.18` *(`u56`)* | `1.06` | `1.269` | `2.12` | `2.32 / 24.8` | `40,635` (`79,040`) | `38.40` (`64`) | `2.8%` | `1,058` | `9.3` | `1.45` (`28%`) | `327/91/17/4` |
| `70` | `71,680` | `13.80` *(`u64`)* | `1.01` | `1.276` | `2.32` | `3.77 / 14.3` | `56,975` (`109,060`) | `61.07` (`124`) | `0.9%` | `933` | `8.9` | `1.40` (`25%`) | `537/160/17/2` |
| **`80`** | **`81,920`** | **`15.18`** | **`1.10`** | **`1.348`** | **`2.52`** | **`5.05 / 16.7`** | **`84,989` (`223,700`)** | **`83.33` (`212`)** | `1.6%` | `1,020` | `8.8` | `1.44` (`27%`) | `739/190/37/5` |

- **Evaluación greedy en NES real (`frame_skip=1`, BFS 30 Hz exacto, `final.pt` == `best.pt`):**
  - **`lvl 18` 1-ply (`10` eps):** `score=65,080` (`max=184,527`), `tr=2.6%`, `pts/L=1,058`, `ret=+60.91`, `pcs=193.1`, `lines=61.50` (`max=136`), `holes=9.1` (`1st@3.6`), `well=1.39` (`R=24%`), `1L=349, 2L=101, 3L=16, 4L=4`, `s@130=179,265` (`1/10`).
  - **`lvl 18` 2-ply (`k=16, pw=1.0`, `5` eps):** `score=164,137` (`max=200,312`), `tr=0.5%`, `pts/L=951`, `ret=+160.68`, `pcs=469.4`, `lines=172.60` (`max=192`), `holes=8.0` (`1st@3.0`), `well=1.20` (`R=16%`), `1L=542, 2L=136, 3L=15, 4L=1`, `s@130=123,088` (`5/5`).
  - **`KS lvl 29` 1-ply (`10` eps, `0.5` mov/fila reales):** **`score=24,730` (`max=68,056`)**, **`lines=17.60` (`max=48`)**, `pcs=76.3`, `holes=5.4` (`1st@4.2`), `pts/L=1,405`, `well=1.58` (`R=28%`), `1L=120, 2L=22, 3L=4, 4L=0`.
- **Lecturas clave:**
  1. **Superó a `Exp. 22` en `Sim` (`84,989` vs `62,168`, `+37%` score; `83.3` vs `58.3` líneas) y aprendió `KS lvl 29` real (`max=48` líneas en 1-ply a `0.5` mov/fila)**, con solo `70%` de las piezas en `lvl 18` y `30%` (`~24k` pcs) en `lvl 29`.
  2. **Por qué `tr` sigue bajo (`1.6–2.6%`):** en `82k` piezas mixtas, la entropía quedó alta (`ent=1.10` vs `0.65` en `Exp. 22`) y el agente nunca llegó a tocar el techo `max_lines=230` en train (`max=212` en eval), por lo que el presupuesto finito de líneas todavía no se activó para presionar contra *singles*.
  3. **Siguiente paso:** continuar desde `Exp. 23` (`--resume`, corrida larga `~2h` con `ent_coef` menor) para cruzar el techo de `230` líneas y medir si el presupuesto finito empuja `tr` y `pts/L` hacia arriba.

## Experimento 24 — `AfterstatePPO` resumido (`+163,840 → 245,760` pcs, `ent_coef=0.003`, `ks_prob=0.15`, `lr=1e-4 → 1e-5`, `mps`)

**Fecha:** 2026-12-25
**Logs:** `runs/Tetris-AfterstatePPO-resnet-nes_score-lvlfeat-mixks-resume-sim-lvl18-20261225T181952Z-{train,test,test-2ply}.jsonl`
**Checkpoints:** `runs/Tetris-AfterstatePPO-resnet-nes_score-lvlfeat-mixks-resume-sim-lvl18-20261225T181952Z-{best,final}.pt`
**Config:** `--resume` desde `Exp. 23 final.pt` (`prev_updates=80, prev_pieces=81,920`), `--sim --level 18 --level-features --max-lines 230 --ks-prob 0.15 --ks-max-lines 150 --reward-mode nes_score --line-weight 1.0 --critic-mode hl_gauss --hl-num-bins 101 --hl-v-min -10.0 --hl-v-max 600.0 --best-metric score --max-pieces 1000 --total-pieces 163840 --rollout-pieces 1024 --update-epochs 2 --minibatch-size 32 --lr 1e-4 --lr-end 1e-5 --lr-warmup-frac 0.05 --ent-coef 0.003 --eval-every 20 --eval-episodes 15 --test-episodes 10 --two-ply-test --two-ply-episodes 5 --two-ply-prior-weight 1.0 --top-k 16 --device mps --seed 100` (`510,648` params, `160` updates).
**Duración:** `2h19m19s` totales (`119.19m` train, `1,246` eps, `49,751` líneas en train estocástico, **`~23.2–27.4 pcs/s`**; `20.1m` test NES real).

- **Curva de evaluación periódica greedy (`15` eps en `Sim`, `lvl 18`, 1-ply, BFS 30 Hz):**

| `upd` | `pcs` acum. | Train `lines` | `ent` | `vl` | `gn` | `v / max_ret` | Eval `score` (`max`) | `lines` (`max`) | `tr` | `pts/L` | `holes` (`1st@`) | `well` (`R%`) | `4L` | `s@130` | `s@230` |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| `20` | `102,400` | `23.94` *(`u16`)* | `0.95` | `1.611` | `2.67` | `10.33 / 43.2` | `82,471` (`207k`) | `72.6` (`165`) | `3.7%` | `1,136` | `7.6` (`4.3`) | `1.65` (`34%`) | `10` | `165k` `(2)` | — |
| `40` | `122,880` | `26.60` *(`u32`)* | `0.97` | `1.541` | `2.41` | `10.68 / 39.8` | `208,551` (`352k`) | `162.3` (`230`) | `5.1%` | `1,285` | `6.9` (`8.6`) | `1.67` (`31%`) | `31` | `158k` `(11)` | `301k` `(4)` |
| `60` | `143,360` | `28.84` *(`u48`)* | `0.86` | `1.613` | `2.67` | `15.29 / 45.0` | `243,341` (`474k`) | `154.7` (`231`) | `9.7%` | `1,573` | `4.6` (`10.7`) | `2.15` (`45%`) | `56` | `207k` `(10)` | `411k` `(4)` |
| `80` | `163,840` | `47.82` | `0.82` | `1.825` | `3.01` | `23.46 / 56.5` | `322,023` (`523k`) | `178.1` (`232`) | `13.9%` | `1,808` | `5.0` (`7.6`) | `2.53` (`56%`) | `93` | `225k` `(12)` | `436k` `(6)` |
| `100` | `184,320` | `43.18` *(`u96`)* | `0.72` | `1.917` | `2.95` | `25.76 / 61.8` | `342,071` (`644k`) | `149.9` (`231`) | `23.1%` | `2,281` | `4.2` (`12.6`) | **`3.48` (`71%`)** | `130` | `287k` `(10)` | **`601k`** `(3)` |
| `120` | `204,800` | `51.46` *(`u112`)* | `0.66` | `2.226` | `3.91` | `33.49 / 80.9` | `431,244` (`690k`) | `179.9` (`231`) | **`24.0%`** | **`2,397`** | `3.4` (`13.5`) | `2.86` (`62%`) | `162` | `282k` `(11)` | `559k` `(8)` |
| `140` | `225,280` | `58.66` *(`u128`)* | `0.67` | `2.007` | `3.66` | `33.25 / 72.1` | `374,207` (`535k`) | `189.1` (`231`) | `16.1%` | `1,979` | **`3.3`** (`12.8`) | `2.50` (`53%`) | `114` | `230k` `(14)` | `491k` `(6)` |
| **`160`** | **`245,760`** | **`58.64`** | `0.79` | `1.879` | `3.96` | `30.97 / 62.0` | **`465,951` (`643k`)** | **`194.6` (`232`)** | `23.8%` | `2,394` | **`3.3`** (`10.1`) | `3.00` (`67%`) | **`174`** | **`293k` (`13`)** | `571k` `(8)` |

- **Evaluación greedy en NES real (`frame_skip=1`, BFS 30 Hz exacto, `final.pt` == `best.pt`):**
  - **`lvl 18` 1-ply (`10` eps, `max_lines=230`):** **`score=518,738` (`max=645,008`)**, **`tr=24.8%`** (`13.0` Tetrises/ep), **`pts/L=2,474`**, `lines=209.70` (`max=231`), **`holes=2.8`** (`1st@7.5`), **`well=2.92` (`R=64%`)**, `1L=687, 2L=283, 3L=108, 4L=130`, **`s@130=286,749` (`10/10`)**, **`s@230=580,763` (`6/10`)**.
  - **`lvl 18` 2-ply (`k=16, pw=1.0`, `5` eps, `max_lines=230`):** **`score=628,491` (`max=691,783`)**, **`tr=28.8%`** (`16.2` Tetrises/ep), **`pts/L=2,791`**, `lines=225.20` (`max=233`), `holes=3.1` (**`1st@19.6`**), **`well=3.02` (`R=65%`)**, `1L=299, 2L=148, 3L=69, 4L=81`, **`s@130=311,324` (`5/5`)**, **`s@230=643,266` (`4/5`)**.
  - **`KS lvl 29` 1-ply (`10` eps, `0.5` mov/fila reales):** **`score=40,690` (`max=179,062`)**, **`tr=13.2%`**, **`pts/L=2,695`**, `lines=15.10` (`max=37`), **`holes=2.4`** (`1st@6.4`), `well=2.82` (`R=57%`), `1L=53, 2L=24, 3L=10, 4L=5`.
- **Lecturas clave:**
  1. **Salto de régimen completo en eficiencia y *stacking* sin ningún shaping manual:** al cruzar el techo `max_lines=230` con `ent_coef=0.003` y `level_features`, el agente desarrolló *right-well stacking* genuino (`R=64–67%`, `well=3.0`), bajó `holes` a `2.8` y multiplicó el puntaje en NES real `lvl 18` **`8.0×`** en 1-ply (`65k → 519k`) y **`3.8×`** en 2-ply (`164k → 628k`, **`max=692k` pre-killscreen**).
  2. **`2-ply` con `pw=1.0` ahora SÍ amplifica los Tetrises:** a diferencia de `Exp. 21/22` donde `2-ply` destruía el `tr` (`8% → 0%`), aquí **`2-ply (pw=1.0)` subió el `tr` de `24.8% → 28.8%`** y **`pts/L` de `2,474 → 2,791`** (`+21%` score y `19.6` piezas iniciales sin huecos).
  3. **En `KS lvl 29` real (`0.5` mov/fila):** incluso en 1-ply metió **`5` Tetrises** (`tr=13.2%`, **`max=179k`**), aunque `lines` avg (`15.1` vs `17.6` en `Exp. 23`) refleja que aún intenta abrir pozo derecho (`R=57%`) en *killscreen*.
  4. **Todavía sin techo:** `upd 160` fue el mejor punto de toda la corrida (`466k` en `Sim`, `519k`/`628k` en NES real) con `ent=0.79` y `gn=3.96` estables. Siguiente salto natural: otro `--resume` (o entrenamiento más largo en GPU Colab L4) hacia `500k–1M` piezas buscando `tr > 50%` y `maxout` (`999,999`).

## Infraestructura: ejecución remota en Google Colab (`run_colab.py`, post-Exp. 23)

- **Motivación:** destrabar corridas largas y ablaciones sin saturar el Apple Silicon local (`mps`).
- **Setup validado (`google-colab-cli==0.8.1`, `uv sync --frozen` en `~23s`):** `Python 3.13.18`, `NVIDIA L4` (`23 GB`), `12` vCPUs, `torch 2.16.0+cu132` (`cuda: True`). Costo medido en cuenta Google AI Pro (`600.00 CU`): **`2.73 CU/hr`** en `L4` (`~220 h` disponibles).
- **Benchmark *smoke* (`Exp. 23`, `4,096` pcs, `4` updates, `eval=3` en `Sim`, `test=1` en NES real headless):**
  - `train_duration_s = 48.68s` → **`84.1 pcs/s`** (incluyendo arranque de CUDA) frente a **`~28.0 pcs/s`** en `mps` local (**`~3.0×` más rápido**).
  - Test NES real headless en Linux: `11.66s` (`score=3,327`, `4` líneas).
  - Impacto proyectado: `Exp. 23` completo (`81,920` pcs) baja de **`49 min` → `~16 min`** (`~0.73 CU`); una corrida de `~2h` local baja a **`~40 min`** (`~1.8 CU`).
- **Runner formalizado (`run_colab.py`):** sin tocar `rl/` ni los `train_*.py`; soporta `--gpu` (`T4`/`L4`/`G4`/`A100`/`H100`), `--batch` + `--continue-on-error`, subida única de `--resume`, descarga incremental de `runs/*.jsonl` y `runs/*.pt` por corrida, log persistido en `runs/colab-<session>-<timestamp>.log`, snapshot de hardware/entorno, tiempos por fase y apagado verificado con reintentos + manejo de `SIGINT`/`SIGTERM`.

## Experimento 24-perf — Micro-benchmark Fases 0–2 en Colab L4 (vectorización, `bf16`/`compile` y rollout multi-env)

**Fecha:** 2026-12-25
**Logs y resultados:** `runs/perf/bench-20261225T204955Z.jsonl` (`38` configuraciones), `runs/perf/colab-tetris-colab-20261225T204919Z.log`
**Hardware / software remoto:** `NVIDIA L4` (`23,034 MiB`, driver `580.82.07`), `12` vCPUs, `52 GiB` RAM, `Python 3.13.18`, `torch 2.16.0+cu132` (`cuda=True`).
**Duración y costo:** `46.5 min` de barrido completo (`~2.27 CU` a **`2.73 CU/hr`**, saldo final `597.08 CU`, VM verificada detenida con `Active assignments: 0`).
**Config común del benchmark:** `bench_afterstate.py --suite all --device cuda`, `level=18`, `critic_mode=hl_gauss`, `reward_mode=nes_score`, `include_level_features=True`, `warmup_updates=1`, `measure_updates=3`, `two_ply_pieces=32`.

### Cambios de código incluidos (Olas 1 y 2)
- **`rl/agents/runtime.py`:** `RuntimeConfig`, `resolve_runtime_config(..., fast_cuda=...)`, `apply_backend_flags`, `autocast_context`, `format_board_tensor`, `prepare_module` (retorna `(raw_module, run_module)` para preservar `_raw_net` sin prefijos `_orig_mod.`) y `make_adam`; desactiva automáticamente flags CUDA en `mps`/`cpu`.
- **`rl/agents/afterstate_ppo_agent.py`:**
  - `update()` vectorizado con **GAE multitrayectoria** (`list[RolloutStep] | list[list[RolloutStep]]`), carga única de tableros `uint8` al dispositivo por update, `Conv2d` empaquetado (sin padding antes del backbone), *scatter* a `(MB, K_max)` con entropía enmascarada sin `NaN` y matemática de pérdida/`HL-Gauss` en `float32`. Paridad `fp32` verificada en CPU vs loop original (`atol=1e-5`: `smooth_l1` `stat_diff=1.79e-7`, `hl_gauss` `stat_diff=2.68e-7`).
  - `select_placements_batch(...)` en un solo forward GPU con LUT de recompensas inmediatas y `cand_boards` opcional en `select_placement(...)` (evita doble `np.stack`). Checkpoints 100% retrocompatibles con `Exp. 19–23`.
- **`train_afterstate_ppo.py`:** flags `--num-envs`, `--env-backend {inproc,mp}`, `--amp`, `--tf32`, `--channels-last`, `--compile`, `--fused-adam`, `--fast-cuda`; rollout multi-env (`inproc` y `mp` con `spawn` conservando `last_placements` en cada worker y transfiriendo solo arrays `uint8` compactos) y `eval_episodes` `1-ply` batcheado en `Sim`.
- **`bench_afterstate.py`:** micro-benchmark unificado Fases 0–2 con warmup descartado, sincronización CUDA/MPS, streaming por fila + escritura incremental JSONL en `runs/`.
- **`run_colab.py`:** provisión vía Colab Public API (`POST colaboratory.googleapis.com/v1beta/runtimes` con `--quota-project`, asignación de L4 en `<8s` frente a los HTTP 503 de `colab new`), listado de artefactos por REST (`colab ls`) y combinación de `setup + snapshot` para evitar timeouts de WebSocket.

### Fase 0 — Baseline `fp32` (`N=1`, `rollout=1,024`, `mb=32`, `c=64, b=4`)

| Config | `bfs_ms/pc` | `rollout_pcs/s` | `update_ms/upd` | `total_pcs/s` | `eval_2ply_ms/pc` | `VRAM (MiB)` | `RSS (MiB)` | `pcs/CU` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase0_baseline_n1` | `1.187` | `229.2` | `7,320.8` | **`86.9`** | `30.88` | `993.6` | `2,059.8` | `114.5k` |

### Fase 1 — Matriz de precisión y compilación en `update()` (`rollout=2,048` fijo, `rollout_pcs/s=228.8`, `bfs=1.206 ms/pc`)

| Red / `mb` | Variante | `update_ms/upd` | Speedup `upd` | `total_pcs/s` | `VRAM (MiB)` | `RSS (MiB)` | `pcs/CU` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=64, b=4` (`mb=32`) | `fp32` | `14,461.7` | `1.00×` | `87.5` | `1,032.3` | `2,098.1` | `115.3k` |
| `c=64, b=4` (`mb=32`) | `+ fused_adam` | `14,412.8` | `1.00×` | `87.7` | `998.7` | `2,104.6` | `115.6k` |
| `c=64, b=4` (`mb=32`) | `+ tf32` | `14,393.5` | `1.00×` | `87.7` | `1,027.1` | `2,117.8` | `115.7k` |
| `c=64, b=4` (`mb=32`) | `+ bf16` | `11,582.1` | `1.25×` | `99.7` | `1,183.1` | `2,471.1` | `131.5k` |
| `c=64, b=4` (`mb=32`) | `+ channels_last` | `10,665.0` | `1.36×` | `104.4` | `1,277.5` | `2,602.8` | `137.7k` |
| `c=64, b=4` (`mb=32`) | **`+ compile(default)`** | **`6,307.0`** | **`2.29×`** | **`134.2`** | **`576.9`** | `2,796.5` | **`177.0k`** |
| `c=64, b=4` (`mb=32`) | `+ compile(max-autotune*)` | `6,199.6` | `2.33×` | `135.2` | `557.7` | `3,062.0` | `178.3k` |
| `c=64, b=4` (`mb=64`) | `fp32` | `14,702.3` | `0.98×` | `86.6` | `1,931.8` | `3,106.6` | `114.2k` |
| `c=64, b=4` (`mb=64`) | `bf16 + channels_last` | `11,502.0` | `1.26×` | `100.1` | `2,204.1` | `3,183.5` | `132.0k` |
| `c=64, b=4` (`mb=64`) | `+ compile(default)` | `6,427.8` | `2.25×` | `133.2` | `1,057.6` | `3,200.8` | `175.6k` |
| `c=64, b=4` (`mb=128`) | `fp32` | `14,593.5` | `0.99×` | `87.0` | `3,474.9` | `3,214.0` | `114.7k` |
| `c=64, b=4` (`mb=128`) | `bf16 + channels_last` | `11,284.7` | `1.28×` | `101.2` | `4,125.3` | `3,216.9` | `133.5k` |
| `c=64, b=4` (`mb=128`) | `+ compile(default)` | `6,294.2` | `2.30×` | `134.3` | `1,959.8` | `3,216.9` | `177.2k` |
| `c=128, b=6` (`mb=64`) | `fp32` | `45,169.4` | `1.00×` | `37.8` | `5,310.3` | `3,226.1` | `49.9k` |
| `c=128, b=6` (`mb=64`) | `tf32 + fused_adam` | `45,120.7` | `1.00×` | `37.9` | `5,216.8` | `3,226.1` | `50.0k` |
| `c=128, b=6` (`mb=64`) | `+ bf16` | `40,199.9` | `1.12×` | `41.7` | `6,046.5` | `3,231.9` | `54.9k` |
| `c=128, b=6` (`mb=64`) | `+ channels_last` | `34,905.3` | `1.29×` | `46.7` | `6,320.5` | `3,244.1` | `61.6k` |
| `c=128, b=6` (`mb=64`) | **`+ compile(default)`** | **`21,859.5`** | **`2.07×`** | **`66.5`** | **`2,825.5`** | `3,392.3` | **`87.7k`** |

*\*`max-autotune-no-cudagraphs`. También se midieron `fused_adam`/`tf32`/`bf16`/`max-autotune` para `mb=64` y `mb=128` con idéntica tendencia (ver JSONL completo).*

### Fase 2 — Escalado multi-env (`c=64, b=4`, `rollout=2,048`, `mb=64`, `fast_cuda=True` → `bf16 + tf32 + fused_adam`, `channels_last=False`, `compile=none`)

| Config | `N` | Backend | `bfs_ms/pc`* | `rollout_pcs/s` | `update_ms/upd` | `total_pcs/s` | `VRAM (MiB)` | `RSS (MiB)` | `pcs/CU` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase2_inproc_n1` | `1` | `inproc` | `1.284` | `177.6` | `13,163.5` | `82.9` | `2,197.9` | `3,392.3` | `109.4k` |
| `phase2_inproc_n4` | `4` | `inproc` | `1.202` | `390.7` | `13,172.9` | `111.2` | `2,204.4` | `3,392.3` | `146.7k` |
| `phase2_inproc_n8` | `8` | `inproc` | `1.206` | `477.0` | `13,260.5` | `116.7` | `2,265.2` | `3,392.3` | `153.9k` |
| `phase2_inproc_n16` | `16` | `inproc` | `1.215` | `523.1` | `13,151.5` | `120.0` | `2,208.6` | `3,392.3` | `158.2k` |
| `phase2_inproc_n32` | `32` | `inproc` | `1.267` | `477.4` | `13,402.1` | `115.8` | `2,244.0` | `3,392.3` | `152.7k` |
| `phase2_mp_n1` | `1` | `mp` | `1.250` | `170.0` | `13,217.4` | `81.1` | `2,215.3` | `3,392.3` | `106.9k` |
| `phase2_mp_n4` | `4` | `mp` | `1.329` | `470.4` | `13,172.5` | `116.8` | `2,242.7` | `3,392.3` | `154.1k` |
| `phase2_mp_n8` | `8` | `mp` | `1.778` | `672.5` | `13,198.7` | `126.1` | `2,147.2` | `3,392.3` | `166.3k` |
| **`phase2_mp_n16`** | **`16`** | **`mp`** | `2.198` | **`883.3`** | `13,322.9` | **`130.9`** | `2,300.8` | `3,392.3` | **`172.7k`** |
| `phase2_mp_n32` | `32` | `mp` | `2.834` | `838.6` | `13,701.7` | `126.9` | `2,348.4` | `3,392.3` | `167.3k` |
| `phase2_eval1ply_batch15` | `15` | `inproc_eval` | `0.000` | **`524.5`** | `0.0` | **`524.5`** | `2,348.4` | `3,392.3` | `691.6k` |

*\*En `mp`, `bfs_ms/pc` suma el tiempo CPU acumulado de todos los workers paralelos (no tiempo de pared); en `inproc`, `bfs_ms/pc ≈ 1.21 ms` sí corresponde a tiempo de pared secuencial (`63.6%` del rollout en `inproc N=16`).*

### Lecturas clave, hallazgos negativos y decisiones
1. **Ganancia real dominante (`2.29×` en `update()` + `5.0×` en rollout):**
   - En `update()`, la combinación **`bf16 + channels_last + torch.compile(default)`** bajó `update_ms` de `14,462 ms → 6,307 ms` (`2.29×` en `c=64, b=4`; `2.07×` en `c=128, b=6`) y además **redujo VRAM a casi la mitad** (`1,032 → 577 MiB` en `mb=32`; `5,310 → 2,825 MiB` en `c=128, b=6`) gracias a la fusión de activaciones de Inductor.
   - En rollout, `mp N=16` escaló de `177.6 → 883.3 pcs/s` (`~5.0×` vs `N=1`), y la evaluación `1-ply` batcheada (`15` eps en paralelo) alcanzó **`524.5 pcs/s`**.
2. **Throughput combinado proyectado (`mp N=16` + `bf16 + channels_last + compile(default)` a `mb=32`, `rollout=2,048`):**
   - Fase 2 corrió con `compile=none` y `channels_last=False` (`update = 13.32 s`), por lo que todavía no midió la suma directa de ambos frentes.
   - Combinando `rollout = 2,048 / 883.33 = 2.32 s` (`26.9%`) + `update = 6.31 s` (`73.1%`) = `8.63 s` por cada `2,048` piezas → **`~237.4 pcs/s`** (**`~313.1k pcs/CU`**), equivalente a **`~2.82×`** sobre el baseline L4 de `Exp. 23` (`84.1 pcs/s`) y **`~8.48×`** sobre la M1 local (`28.0 pcs/s`).
   - Costo proyectado para **`1M` piezas:** **`~1.17 h` / `~3.19 CU`** en L4.
3. **Hallazgos negativos explícitos (lo que NO ayudó o regresionó):**
   - `fused_adam` y `tf32` solos en `fp32`: cambio **`<0.5%`** (`14,462 → 14,394 ms`).
   - `compile(max-autotune-no-cudagraphs)` vs `compile(default)`: ganancia marginal **`<2%`** (`6,307 → 6,200 ms`) con mayor costo de compilación; Inductor advierte `Not enough SMs to use max_autotune_gemm mode` en L4.
   - Subir `minibatch_size` a `64` o `128` en `c=64, b=4`: **cero speedup** sobre `mb=32` (`6,307` vs `6,428` / `6,294 ms`) mientras **triplica VRAM** (`577 → 1,960 MiB`), porque `mb=32` (`~960` tableros) ya satura el compute de la L4. Conviene mantener `mb=32` (preserva además la dinámica PPO exacta de `Exp. 22–24`).
   - `N=32` regresiona frente a `N=16` tanto en `inproc` (`523 → 477 roll/s`) como en `mp` (`883 → 839 roll/s`) por sobre-suscripción de las `12` vCPUs y overhead IPC.
4. **Decisión sobre Ola 4 (`bfs-native` en Rust/C): DIFERIDA para `1-ply` en L4.**
   - Con `mp N=16`, el rollout completo ya es solo **`2.32 s` (`26.9%`)** frente a **`6.31 s` (`73.1%`)** del `update()` compilado. Eliminar por completo el BFS solo aceleraría el total en `~1.15–1.20×`.
   - `bfs-native` solo se justifica si pasamos a **`2-ply` dentro del entrenamiento** o a GPUs mucho más rápidas (`A100`/`H100`) donde `update()` deje de dominar.
5. **Próximo paso (Fase 4):** correr un *sanity check* de aprendizaje (`8k–16k` piezas) en `train_afterstate_ppo.py` combinando `--num-envs 16 --env-backend mp --fast-cuda --channels-last --compile default --minibatch-size 32 --rollout-pieces 2048` para confirmar el `~237 pcs/s` real y verificar estabilidad (`kl`, `ent`, `gn`, `v_loss`, `eval score`) antes de lanzar una corrida larga (`500k–1M` pcs).

### Sanity check Fase 4 (`Exp24-sanity-fast-cuda`, validación end-to-end en L4)

- **Comando:** `train_afterstate_ppo.py --level 18 --sim --level-features --reward-mode nes_score --critic-mode hl_gauss --num-envs 16 --env-backend mp --fast-cuda --rollout-pieces 2048 --minibatch-size 32 --total-pieces 16384 --eval-every 4 --eval-episodes 15 --test-episodes 5 --name Exp24-sanity-fast-cuda --device cuda`
- **Runtime resuelto:** `{'device': 'cuda', 'amp': 'bf16', 'tf32': True, 'fused_adam': True, 'channels_last': True, 'compile_mode': 'default'}` en `NVIDIA L4` (`us-west4`, `2.73 CU/hr`).
- **Artefactos:** `runs/perf/Exp24-sanity-fast-cuda-20261225T214103Z-{train,test}.jsonl` y `-{best,final}.pt`.
- **Throughput y costo real:** `4m 06s` totales (`0.16 CU` consumidas, VM confirmada detenida con `Active assignments: 0`). Train `125.5 s` (`upd 1` = `65.2 s` incluyendo compilación inicial de `torch.compile`; `upd 2–8` = `14,336` pcs en `60.3 s` incluyendo `2 × 15`-ep evals = **`237.7 pcs/s` sostenidos**, **`~313k pcs/CU`**, coincidiendo al `0.1%` con la proyección de `237.4 pcs/s`).
- **Estabilidad PPO y checkpoints:** sin divergencias bajo `bf16` + `compile`: `kl` en `0.0037–0.0176`, `ent` `3.05 → 2.64`, `vl` `1.130 → 1.063`, `gn` `0.38–2.37`. Eval `Sim` (`15` eps): `upd 4` `score=6,055` (`max=9,880`), `upd 8` `score=5,523` (`max=17,860`, `max_lines=23`). Test en NES real (`5` eps): `best.pt` `score=4,431` (`5.40` líneas), `final.pt` `score=4,191` (`5.00` líneas). Guardado y recarga de `best.pt`/`final.pt` vía `_raw_net` verificados sin errores.

### Exp. 24-rust (Simulador/BFS en Rust + wheel precompilada en L4)

- **Implementación:** crate `rust_tetris/` (`tetris_rs`, PyO3 `0.23` con `abi3-py312` compatible con Python `3.12`/`3.13`/`3.14`) con bitboards `[u16; 20]` (`FULL_ROW = 0x03FF`), búsqueda 30 Hz exacta indexada en pila (`3,800` estados, sin `HashMap`) y `RustVectorSimEnv` en proceso con liberación de GIL durante el BFS.
- **Wheels precompiladas (`scripts/build_rust_wheel.py`):**
  - macOS Apple Silicon: `wheels/tetris_rs-0.1.0-cp312-abi3-macosx_11_0_arm64.whl` (`262 KB`).
  - Colab Linux (`x86_64`, compilación cruzada vía `zig`): `wheels/tetris_rs-0.1.0-cp312-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl` (`266 KB`), empaquetada automáticamente por `run_colab.py` e instalada en `.venv` (`uv pip install --python .venv/bin/python --force-reinstall --no-deps wheels/*.whl` + `uv run --no-sync python`).
- **Paridad y velocidad en M1 (`lvl 18`):**
  - Gate de paridad `100%` contra Python `enumerate_placements`: **`691` casos (`12,571` colocaciones)** en niveles `0/9/18/19/29`, *overhangs*/*tucks*, `gravity_frames`, `max_moves_per_drop` y validación de *waypoints* → **`0` discrepancias**.
  - Latencia BFS `lvl 18`: Python `0.8444 ms/pc` → Rust (`Placement`) `0.0440 ms/pc` (**`19.2×`**) → Rust crudo (`enumerate_placements_rs`) **`0.0183 ms/pc`** (**`46.2×`**).
  - `_RustVectorSimEnv` (`N=8`, un solo proceso sin `mp`): **`0.0233 ms/pc`** (**`42,842 env-steps/s`**).
- **Validación end-to-end en Colab L4 (`Exp24-sanity-rust-l4`, `--num-envs 16 --env-backend rust --fast-cuda --rollout-pieces 2048 --minibatch-size 32`):**
  - Instalación de wheel en `0.86 ms`, costo total **`0.03 CU`**.
  - Throughput sostenido: **`265.0 pcs/s`** (vs `237.7 pcs/s` con `mp N=16`, **`+11.5%`** adicional eliminando procesos e IPC), equivalente a **`~349k pcs/CU`** (**`~2.86 CU` / `~1.05 h` por `1M` piezas**, **`~3.15×`** sobre el baseline L4 de `Exp. 23` y **`~9.46×`** sobre M1).
  - Test NES real `2-ply` incluido en el sanity check: `score=29,573` (`max=31,021`).

### Exp. 24-mps (Ablación local Apple M1 8 GB)

Medición controlada en `mps` (`rollout=1,024`, `2` epochs, `c=64, b=4`, `hl_gauss 101 bins`, `fp32`):

| Config | `mb` | `channels_last` | `update_ms/upd` | Pico `RSS` | Observación |
| --- | ---: | --- | ---: | ---: | --- |
| `mps fp32` | `16` | `False` | `34,392.3` | `354.9 MiB` | Bajo consumo RAM, limitado por launches |
| **`mps fp32 + cl`** | **`16`** | **`True`** | **`26,270.7`** | **`1,037.5 MiB`** | **Más rápido (`1.31×` vs `mb=16`, `1.12×` vs `mb=32`), RAM segura** |
| `mps fp32` | `32` | `False` | `29,427.6` | `2,344.9 MiB` | Baseline previo (`~28–30 pcs/s` totales) |
| `mps fp32 + cl` | `32` | `True` | `35,961.5` | `2,344.9 MiB` | **Regresión `-22%`** por presión de memoria unificada (8 GB) |
| `mps fp32` | `64` | `False` | *(cancelado >270s)* | *(swap)* | **Inseguro en M1 de 8 GB** |

- **Receta segura recomendada para M1 local (8 GB):** `--sim --env-backend rust --num-envs 4 --rollout-pieces 1024 --minibatch-size 16 --channels-last` (evita `mp` y `mb >= 32` con `channels_last`, manteniendo RSS `~1 GB`). `rl/agents/runtime.py` habilita `--channels-last` explícito en `mps` manteniendo `False` por defecto para no regresionar `mb=32`.

## Experimento 25 (parcial) — `AfterstatePPO` en Colab L4 (`rust N=16`, `--fast-cuda`, `245k → 450k` pcs)

**Fecha:** 2026-12-25
**Logs y artefactos:** `runs/colab-tetris-exp25-20261225T223744Z.log`, `runs/Exp25-AfterstatePPO-1M-lvl18-rust-l4-20261225T223849Z-best.pt` *(no se descargó `train.jsonl` ni `final.pt` por caída del WebSocket)*
**Config:** `--resume` desde `Exp. 24 final.pt` (`prev_updates=240, prev_pieces=245,760`), `--sim --num-envs 16 --env-backend rust --fast-cuda --rollout-pieces 2048 --minibatch-size 32 --update-epochs 2 --level 18 --level-features --max-lines 230 --ks-prob 0.15 --ks-max-lines 150 --reward-mode nes_score --line-weight 1.0 --critic-mode hl_gauss --hl-num-bins 101 --hl-v-min -10.0 --hl-v-max 600.0 --best-metric score --max-pieces 1000 --total-pieces 819200 --lr 8e-5 --lr-end 8e-6 --lr-warmup-frac 0.03 --ent-coef 0.003 --eval-every 25 --eval-episodes 15 --test-episodes 10 --two-ply-test --two-ply-episodes 5 --two-ply-prior-weight 1.0 --top-k 16 --seed 200`.
**Estado y costo:** interrumpido tras **`~9 min`** por **`RuntimeError: Connection was lost.`** en `colab_cli/runtime.py:305` (suspensión de la laptop macOS → caída del WebSocket; el `finally` de `run_colab.py` rescató `best.pt` y apagó la VM con `Active assignments: 0`). Costo: **`0.28 CU`** (`596.89 → 596.61 CU`).
- **Observación de perfilado (`upd 1`, incluyendo compilación):** `33.8 pcs/s`, desglose **`t=35% / 0% / 65%`** (`infer / env / update`) — el simulador/BFS en Rust (`N=16`) quedó en **`0%` del tiempo de pared**.

### Salto medido en `best.pt` rescatado (`upd 100/400`, `450,560` pcs totales, `Sim` 1-ply `15` eps `lvl 18`)

| Métrica | `Exp. 24 final.pt` (`245.8k` pcs) | **`Exp. 25 best.pt` (`450.6k` pcs)** | Delta |
| --- | ---: | ---: | ---: |
| `avg_score` | `465,951` | **`614,593`** | **`+31.9%`** |
| `max_score` | `643k` | **`858,760`** | **`+216k`** |
| `tetris_rate` | `23.8%` | **`36.2%`** | **`+12.4 pp`** |
| `pts_per_line` | `2,394` | **`3,055`** | **`+27.6%`** |
| `avg_lines` (`max`) | `194.6` (`232`) | **`201.2`** (`233`) | `+6.6` |
| `score_at_130` (`reached`) | `293k` (`13/15`) | **`362,462`** (`13/15`) | **`+23.7%`** |
| `score_at_230` (`reached`) | `571k` (`8/15`) | **`728,956`** (`9/15`) | **`+27.7%`** |
| `mid_holes` | `3.3` | **`2.05`** | **`-38%`** |
| `first_hole_pc` | `10.1` | **`27.7`** | **`2.74×`** |
| `avg_well_depth` (`R%`) | `3.00` (`67%`) | **`3.77`** (`70.2%`) | `+0.77` |

- **Hallazgo operativo:** `run_colab.py` mantiene la ejecución atada a un WebSocket en streaming desde `colab exec`; si la laptop se suspende o pierde red, `colab exec` aborta y `run_colab.py` apaga la VM. Para corridas largas (`~1h`), hace falta mantener el Mac despierto (`caffeinate -i`, tapa abierta) **o** lanzar el proceso remoto desacoplado (`nohup`) y reconectar para descargar artefactos.
- **Siguientes pasos:** este `best.pt` (`450.6k` pcs, sin estado de optimizador) ya es un salto enorme hacia el `maxout` (`859k` en `Sim`). Si se quiere continuar desde él (o correr `~1h` sin depender de la laptop), conviene primero evaluar `best.pt` en NES real `lvl 18` (`1-ply`/`2-ply`) o lanzar un nuevo run desde él con `nohup` / `caffeinate`.

## Experimento 25b — `AfterstatePPO` desacoplado en Colab L4 (`450.6k → 1,065.0k` pcs, **MAXOUT en NES real**)

**Fecha:** 2026-12-25
**Logs y artefactos:** `runs/Exp25b-AfterstatePPO-1M-lvl18-rust-l4-20261225T225305Z-{train,test,test-2ply}.jsonl`, `-{best,final}.pt`, `runs/colab-tetris-exp25b-20261225T225154Z.log`, `runs/colab-tetris-exp25b-20261225T231226Z.log`.
**Config:** `--resume` desde `Exp. 25 best.pt` (`prev_updates=340, prev_pieces=450,560`, Adam reiniciado en limpio), `--sim --num-envs 16 --env-backend rust --fast-cuda --rollout-pieces 2048 --minibatch-size 32 --update-epochs 2 --level 18 --level-features --max-lines 230 --ks-prob 0.15 --ks-max-lines 150 --reward-mode nes_score --line-weight 1.0 --critic-mode hl_gauss --hl-num-bins 101 --hl-v-min -10.0 --hl-v-max 600.0 --best-metric score --max-pieces 1000 --total-pieces 614400 --lr 6e-5 --lr-end 6e-6 --lr-warmup-frac 0.05 --ent-coef 0.003 --eval-every 25 --eval-episodes 15 --test-episodes 10 --two-ply-test --two-ply-episodes 5 --two-ply-prior-weight 1.0 --top-k 16 --seed 250`.
**Duración y costo:** **`52.45m`** totales en VM (`22.53m` train **`1,351.9s`** + `29.9m` test NES real redundante de `final.pt` y `best.pt`). Costo total: **`2.36 CU`** (`596.61 → 594.25 CU`, VM detenida con `Active assignments: 0`): **`~1.03 CU` train** vs **`~1.33 CU` test NES real**.
- **Throughput real sostenido (L4, `rust N=16`, `--fast-cuda`):** escaló de `335.1` (`upd 30`) → **`455.9 pcs/s`** (`upd 300`, **`t=23% infer / 2% env / 75% update`**, GPU `87–88%`, `968 MiB` VRAM) — **`~601k pcs/CU`** (**`~1.66 CU` / `~37 min` por `1M` pcs**).

### Curva de evaluación periódica greedy (`Sim`, `15` eps, `lvl 18`, 1-ply)

| `upd` | `pcs` acum. | Train `lines` | `ent` | `vl` | `gn` | Eval `score` (`max`) | `lines` (`max`) | `tr` | `pts/L` | `holes` (`1st@`) | `well` (`R%`) | `s@130` (`n`) | `s@230` (`n`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `25` | `502k` | — | — | — | — | `556,948` (`791k`) | `190.5` (`233`) | `34.7%` | `2,923` | `1.8` (`12.1`) | `3.71` (`70%`) | `370k` (`13`) | `695k` (`9`) |
| `50` | `553k` | `122.3` *(`u60`)* | `0.44` | `1.989` | `3.82` | `607,291` (`889k`) | `197.1` (`233`) | `37.5%` | `3,081` | `2.1` (`22.5`) | `4.17` (`76%`) | `369k` (`14`) | `733k` (`9`) |
| `75` | `604k` | — | — | — | — | `695,624` (`882k`) | `207.6` (`232`) | `42.0%` | `3,351` | `2.0` (`13.7`) | `4.31` (`73%`) | `377k` (`14`) | `784k` (`12`) |
| `100` | `655k` | `118.2` *(`u90`)* | `0.51` | `2.322` | `5.09` | `696,252` (`908k`) | `202.3` (`231`) | `44.7%` | `3,441` | `1.7` (`15.2`) | `4.51` (`77%`) | `419k` (`14`) | `797k` (`9`) |
| `125` | `707k` | `95.1` *(`u120`)* | `0.49` | `2.168` | `4.21` | `693,361` (`946k`) | `198.3` (`233`) | `45.2%` | `3,496` | `1.5` (`33.5`) | `4.51` (`76%`) | `432k` (`13`) | `823k` (`10`) |
| `150` | `758k` | `125.1` | `0.46` | `2.230` | `4.67` | `708,449` (`948k`) | `191.9` (`233`) | `49.9%` | `3,691` | `1.4` (`25.2`) | `4.50` (`75%`) | `450k` (`13`) | `872k` (`9`) |
| `175` | `809k` | `142.8` *(`u180`)* | `0.46` | `2.254` | `5.94` | `639,643` (`961k`) | `188.4` (`233`) | `45.3%` | `3,395` | `2.0` (`24.3`) | `4.29` (`73%`) | `414k` (`15`) | `813k` (`7`) |
| `200` | `860k` | — | — | — | — | `722,639` (**`1,002,900`**) | `196.9` (`233`) | `48.5%` | `3,669` | `1.9` (`9.4`) | `4.41` (`75%`) | `427k` (`13`) | `868k` (`10`) |
| `225` | `911k` | `169.8` *(`u210`)* | `0.36` | `2.208` | `5.17` | `745,377` (`966k`) | `203.4` (`233`) | `48.2%` | `3,665` | `1.7` (`18.4`) | `4.59` (`76%`) | `432k` (`13`) | `853k` (`12`) |
| `250` | `963k` | `148.4` *(`u240`)* | `0.39` | `2.125` | `4.34` | `733,684` (**`1,052,360`**) | `191.5` (`232`) | **`52.8%`** | **`3,832`** | **`1.4`** (`19.9`) | **`4.99` (`82%`)** | **`459k`** (`13`) | **`921k`** (`7`) |
| `275` | `1,014k` | `151.2` *(`u270`)* | `0.41` | `2.250` | `5.56` | `765,113` (**`1,009,200`**) | `214.3` (`232`) | `45.8%` | `3,570` | `1.6` (`18.2`) | `4.59` (`77%`) | `413k` (`15`) | `857k` (`11`) |
| **`300`** | **`1,065k`** | `150.1` | `0.44` | `2.277` | `6.26` | **`807,119`** (`988k`) | **`217.5`** (`233`) | `48.6%` | `3,711` | `1.8` (`17.5`) | `4.45` (`79%`) | `436k` (**`15`**) | `876k` (**`12`**) |

### Evaluación greedy en NES real (`frame_skip=1`, BFS 30 Hz exacto, `final.pt` == `best.pt`)

| Modo | `score` avg (`max`) | `tr` | `pts/L` | `lines` (`max`) | `pcs` | `holes` (`1st@`) | `well` (`R%`) | `1L/2L/3L/4L` | `s@130` (`n`) | `s@230` (`n`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| **`lvl 18` 1-ply** (`10` eps) | **`800,846`** (**`999,999`**) | **`47.4%`** | **`3,675`** | `217.9` (`233`) | `560.2` | `1.6` (`37.1`) | `4.53` (`81%`) | `454/204/95/258` | **`450,853`** (`9/10`) | **`874,026`** (`8/10`) |
| **`lvl 18` 2-ply** (`k=16, pw=1`, `5` eps) | **`955,003`** (**`999,999`**) | **`57.9%`** | **`4,141`** | **`230.6`** (`231`) | `586.0` | **`1.1`** (**`67.6`**) | **`4.80` (`84%`)** | `221/81/34/167` | **`491,598`** (`5/5`) | **`955,003`** (`5/5`) |
| **`KS lvl 29` 1-ply** (`10` eps, `0.5` mov/fila) | **`75,673`** (**`352,591`**) | **`58.5%`** | **`5,821`** | `13.0` (`57`) | `61.9` | **`0.8`** (`19.0`) | `4.37` (`75%`) | `32/11/0/19` | — | — |

### Infraestructura refactorizada (`colab_runner/`) y lecturas clave
1. **Refactorización a paquete `colab_runner/` (`python -m colab_runner`):** eliminados los 3 scripts sueltos (`run_colab.py`, `scripts/colab_alloc.py`, `scripts/colab_remote.py`), reemplazados por `colab_runner/{__init__,__main__,cli,alloc,remote}.py` con soporte completo desacoplado (`--detach`, `--status`, `--logs`, `--attach`) sin scripts bash/python embebidos.
2. **Test en NES real desactivado por defecto en Colab:** tras medir que el test real consumió **`~1.33 CU` (`29.9m`, >56% de la factura)** mientras el train duró **`22.5m` (`~1.03 CU`)**, se agregó guarda `if args.test_episodes <= 0:` en `train_afterstate_ppo.py` y `_ensure_no_remote_test()` en `colab_runner/cli.py`.
3. **Maxout alcanzado en `1-ply` y `2-ply` en NES real, con `5/5` (`100%`) llegando a *killscreen*:** en `2-ply` el retorno sin tope promedió **`+980.92`** (`~981k` uncapped), con transición **`492k`**, **`57.9%` TRT** y **`67.6` piezas iniciales sin huecos**. En `KS lvl 29` real (`0.5` mov/fila) metió **`19` Tetrises** (`tr=58.5%`, **`max=352,591`**, `max=57` líneas).
4. **Curva todavía en subida:** `upd 300` fue el máximo `Sim` (`807,119`, `best.pt == final.pt`), así que aún hay margen claro para seguir mejorando `TRT` (`58% → 70%+`) y supervivencia `KS 29+`.
