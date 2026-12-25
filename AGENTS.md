# AGENTS.md

Instrucciones operativas y contexto técnico para agentes de código que trabajen en este repositorio. La presentación general, resultados y uso público están en `README.md`.

## Entorno y comandos
- Gestor de paquetes: `uv` con `pyproject.toml` + `uv.lock` (`requires-python = ">=3.13,<3.15"`, entorno local en Python 3.14).
- Ejecutar scripts siempre con `uv run python ...`.
- En entornos restringidos, usar `MPLCONFIGDIR=/tmp/matplotlib` para evitar que `matplotlib` reconstruya su caché en `$HOME/.matplotlib`.
- Ventanas GUI (`render=True` con `pyglet` / `nes-py`): en macOS fallan dentro del sandbox por errores XPC (`hiservices-xpcservice` / `view-bridge`); ejecutar fuera del sandbox.
- `uvx ruff` falla dentro del sandbox al crear temporales en el directorio de herramientas de `uv`; ejecutar con `BypassSandbox: true`.
- Verificación antes de cerrar cambios en código del repo:
  - `uvx ruff format <paths>`
  - `uvx ruff check <paths>`
  - `uvx ty check <paths>`

## Mapa rápido del código
- `rl/environments/tetris.py`: `TetrisGymEnv` sobre `gym_tetris.TetrisEnv` (`TetrisA-v4`), `copy_screen=True` por defecto, `level`, `_skip_start_screen()`, `_did_reset()`, `make_vector_env(...)` (`AsyncVectorEnv`, `shared_memory=True`, `AutoresetMode.NEXT_STEP`) y `REWARD_MODES`.
- `rl/environments/placements.py`: constantes exactas de NES RAM (`PIECE_OFFSETS`/`ROTATE_A`/`ROTATE_B`), `enumerate_placements(..., gravity_frames=...)` con reloj de frames exacto a 30 Hz (`heapq`, *1-frame input latency* compensado con `frames_on_row`, verificado `879/879` = `100%` vs. NES real en `lvl 9/18/19/29`), `TetrisPlacementEnv` *closed-loop* y `SimTetrisPlacementEnv` 1:1 en NumPy.
- `rl/agents/`: `QAgent`, `RandomAgent`, `DeepQAgent` (`nature`/`dueling`/`impala`), `PPOAgent` (`nature`/`impala`), `AfterstateAgent` (`KataGoAfterstateNet` / `cnn`, Polyak, 1-ply/2-ply) y `AfterstatePPOAgent` (`HL-Gauss` critic, `nes_score`, `level-features`, 2-ply opcional con prior estilo Gumbel).
- `rl/experiment.py`: runner de experimentos, `EpisodeResults`, `ExperimentResults` y guardado en `runs/*.jsonl`.
- CLIs: `main.py` (`DeepQAgent`), `train_ppo.py` (`PPOAgent`), `train_afterstate.py` (`AfterstateAgent`), `train_afterstate_ppo.py` (`AfterstatePPOAgent`) y `run_colab.py` (wrapper remoto sobre `google-colab-cli`).
- Bitácora completa: `EXPERIMENTS.md` (Exp. 1–23) y `NOTES.md`.

## Ejecución remota en Colab (GPU L4)
- `run_colab.py` levanta una sesión de Colab (`--gpu` en `T4`/`L4`/`G4`/`A100`/`H100`, `L4` por defecto a `2.73 CU/hr`) aprovisionando vía Colab Public API (`--quota-project` / `COLAB_QUOTA_PROJECT`, por defecto `gen-lang-client-0881044613`), empaqueta solo el código (`rl/`, `*.py`, `pyproject.toml`, `uv.lock`), corre `uv sync --frozen` (Python `3.13.18` + `torch` CUDA), ejecuta uno o varios CLIs con `--device cuda` por defecto, hace *streaming* de stdout/stderr, usa `colab ls` REST para detectar/descargar nuevos `runs/*.jsonl` y `runs/*.pt` al terminar cada corrida y apaga la VM con reintentos + verificación en `finally` (también ante `SIGINT`/`SIGTERM`, salvo `--keep-session`).
- Soporta `--resume <checkpoint_local>` automáticamente (lo sube una sola vez y reescribe el path remoto); `--resume` existe en `train_afterstate.py` y `train_afterstate_ppo.py`.
- Soporta multi-runs/ablaciones en una sola VM con `--batch <archivo>` (una línea por comando, `#` comentarios) y `--continue-on-error`.
- Flags recomendados de producción para entrenamiento rápido en L4 (`train_afterstate_ppo.py`): `--sim --num-envs 16 --env-backend mp --fast-cuda --rollout-pieces 2048 --minibatch-size 32` (`--fast-cuda` activa `tf32`, `fused_adam`, `bf16`, `channels_last` y `compile=default`; medido en `Exp. 24-perf`: `~237 pcs/s` proyectado, `~313k pcs/CU`, `~3.2 CU` / `~1.2 h` por `1M` pcs, vs `84.1 pcs/s` baseline en `Exp. 23` y `~28.0 pcs/s` en `mps` local).
- `colab exec` corta tras silencio > `--timeout` (30s por defecto); `run_colab.py` usa streaming + `--idle-timeout 600`.

## Gotchas y problemas conocidos
- `nes-py` reutiliza el mismo buffer `self.screen` entre `reset()` y `step()`; mantener `copy_screen=True` por defecto.
- Con `frame_stack=4` y `batch_size=128`, `mps` supera ampliamente a `cpu`. En `2-ply`, `encode_boards` (`fp32`) es el cuello de botella (`~82%`); `fp16` autocast empeora el tiempo en Apple Silicon y no hay kernels `Conv2d` `fp8` en `mps`.
- `TetrisGymEnv._get_custom_reward()` es un placeholder que retorna `0.0`.
- En el NES real, a `30 Hz` de tapping el techo físico en *killscreen* (`lvl 29+`) es `0.5` mov/fila. No volver al contador entero `gravity_frames // 2` porque sobreestima `lvl 29` (`2×`) y trunca `lvl 18` (`1.5 → 1.0`).
- `runs/` y `*.pt` están ignorados en `.gitignore`.

## Git
- Los commits locales usan firma SSH vía agente de 1Password.
- No hacer commits ni pushes salvo que se solicite explícitamente.
