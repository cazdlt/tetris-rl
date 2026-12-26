# Tetris RL

Experimentos de Reinforcement Learning aplicados a **NES Tetris** (`gym-tetris` + `nes-py` + `PyTorch` en Apple Silicon `mps`), recorriendo desde control frame-a-frame con DQN/PPO hasta agentes de *afterstates* con búsqueda de colocaciones por BFS a 30 Hz exactos y `AfterstatePPO` (`KataGo ResNet` + crítico `HL-Gauss`).

Toda la bitácora de corridas (Exp. 1–23), hipótesis, auditorías y notas técnicas está en [`EXPERIMENTS.md`](EXPERIMENTS.md) y [`NOTES.md`](NOTES.md).

## Resultados principales

De `0` líneas en control puro frame-a-frame a **`398` líneas (`lvl 18`, 2-ply)** y **`max=48` líneas en killscreen (`lvl 29`, 1-ply)** evaluados en el emulador NES real (`frame_skip=1`):

| Exp | Enfoque | Nivel | Evaluación en NES real (greedy) |
| ---: | --- | :---: | --- |
| 1–6 | `DQN` (`Nature` / `Dueling` / `IMPALA`, píxeles) | 9 / 18 | `0` líneas en test (*reward hacking* del pilar central) |
| 7–10 | `DQN` / `PPO Nature` (`survival_v3`/`v4`, `e=8`) | 9 | `0` líneas en test (`1–2` en train) |
| 11 | `PPO Nature` (`stack=4`, ROI, `survival_v3`, `tap_release`) | 9 | `14` líneas en train (`512k` pasos), `0` en test greedy |
| 14–15 | `Afterstate CNN` (`20×10`, BFS *tucks/spins*; `15` en `--sim`) | 9 | `2.2` / `2.1` líneas/ep (`max=4` / `3`, `1-ply`) |
| 16 | `Afterstate ResNet-KataGo` (`--sim`, reward `nes`, Polyak) | 9 | `4.40` (`1-ply`) · **`10.90`** (`2-ply`, `max=21`) líneas/ep |
| 17–18 | `Afterstate ResNet` (ablación `TD(n)` y `c=64`, `lw=2.0`) | 9 | `5.40` (`1-ply`) · `14.27` (`2-ply`) líneas/ep |
| 19–20 | `AfterstatePPO ResNet` (`nes`, `123k` pcs) | 9 | `82.67` (`1-ply`) · **`196.07`** (`2-ply`, `15/15` trunc.) líneas/ep |
| 21 | `AfterstatePPO ResNet` (`HL-Gauss 61`, `max_pieces=1000`) | 18 | `78.07` (`1-ply`) · **`398.0`** (`2-ply`, `5/5` llegan a `lvl 45`) líneas/ep |
| 22 | `AfterstatePPO ResNet` (`nes_score`, `HL-Gauss 101`) | 18 | `72k` pts / `54.3` líneas (`1-ply`) · `185k` pts / `193.0` líneas (`2-ply`) |
| 23 | `AfterstatePPO ResNet` (`level-features`, mix `lvl 18`+`29`, BFS 30 Hz exacto) | 18 / 29 | `lvl 18`: `65k` pts (`1-ply`) · `164k` pts / `172.6` líneas (`2-ply`)<br>`lvl 29` *killscreen*: `24.7k` pts / `17.6` líneas (`max=48`, `1-ply`) |

<p align="center">
  <img src="assets/checkpoints_comparison.png" alt="Comparación de tableros Exp. 3–6" width="800" />
  <br />
  <em>Tableros de control puro (Exp. 3–6): pilar central en IMPALA (NOOP/B) vs. reparto horizontal en Dueling.</em>
</p>

## Arquitectura del repositorio

```text
├── train_dqn.py               # CLI para DeepQAgent (DQN / Double DQN)
├── train_ppo.py               # CLI para PPOAgent vectorizado (píxeles)
├── train_afterstate.py        # CLI para AfterstateAgent (Q-learning de afterstates)
├── train_afterstate_ppo.py    # CLI para AfterstatePPOAgent (actor-crítico sobre afterstates)
├── colab_runner/              # Módulo CLI (`python -m colab_runner`) para correr en GPU de Google Colab
├── rl/
│   ├── experiment.py          # Runner de experimentos y guardado en runs/*.jsonl
│   ├── environments/
│   │   ├── tetris.py          # TetrisGymEnv (TetrisA-v4), FrameSkip/tap_release y rewards
│   │   ├── placements.py      # BFS a 30 Hz exactos, TetrisPlacementEnv y SimTetrisPlacementEnv
│   │   └── environment.py     # Interfaz base de entornos
│   └── agents/
│       ├── afterstate_ppo_agent.py  # AfterstatePPO + KataGo ResNet + HL-Gauss + 2-ply
│       ├── afterstate_agent.py      # AfterstateAgent (CNN / ResNet + Polyak)
│       ├── ppo_agent.py             # PPO sobre píxeles (Nature / IMPALA)
│       ├── deep_q_agent.py          # DQN / Double DQN (Nature / Dueling / IMPALA)
│       ├── vision.py                # Preprocesamiento ROI / NEXT / frame stacking
│       └── q_agent.py, random.py    # Agentes base
├── EXPERIMENTS.md             # Bitácora detallada de experimentos (Exp. 1–23)
└── NOTES.md                   # Notas técnicas, arquitectura y gotchas
```

## Fidelidad con el NES real

`rl/environments/placements.py` reproduce la física y los offsets de piezas de la RAM de NES Tetris:
- Enumeración de colocaciones por BFS con reloj de frames exacto a **30 Hz** (`heapq`), propagando `gravity_frames` según el nivel real (incluye `0.5` mov/fila en *killscreen* `lvl 29+`).
- Compensación de la latencia de input de 1 frame del NES (`frames_on_row`) para ejecutar *tucks* y *spins* sin caer en *soft-drop lock*.
- Verificado en batería multi-seed contra el emulador NES real: **`879/879` (`100.00%`)** en niveles `9`, `18`, `19` y `29`.

## Instalación y uso

Requiere Python `3.13` o `3.14` y [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

Las dependencias principales (`gym-tetris>=4.0.0`, `nes-py>=9.0.1`, `gymnasium>=1.0.0`, `torch>=2.0.0`, `numpy>=2.0.0`, `matplotlib`, `seaborn`) se instalan directo desde PyPI.

### Ejemplos de ejecución

```bash
# AfterstatePPO en simulador 1:1 con evaluación final en NES real (1-ply y 2-ply)
uv run python train_afterstate_ppo.py --sim --level 18 --total-pieces 81920 --two-ply-test

# Afterstate Q-learning (KataGo ResNet + Polyak)
uv run python train_afterstate.py --sim --level 9 --episodes 1000 --two-ply-test

# PPO sobre píxeles (8 entornos en paralelo)
uv run python train_ppo.py --num-envs 8 --reward-mode survival_v3 --tap-release

# Deep Q-Network sobre píxeles
uv run python train_dqn.py --arch dueling --reward-mode survival_v3 --num-envs 1
```

### Ejecución remota en Google Colab (GPU L4)

Requiere [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) autenticado (`uv tool install google-colab-cli`). `python -m colab_runner` reutiliza los mismos CLIs, sincroniza con `uv sync --frozen`, soporta ejecución desacoplada (`--detach`/`--status`/`--logs`/`--attach`), descarga los nuevos `*.jsonl` y `*.pt` a `./runs/` y apaga la VM al finalizar:

```bash
# Corrida desacoplada (seguro cerrar la laptop; sube --resume si se indica)
uv run python -m colab_runner --gpu L4 --session exp25 --detach -- \
  train_afterstate_ppo.py --sim --level 18 --level-features \
  --reward-mode nes_score --critic-mode hl_gauss \
  --total-pieces 819200 --eval-every 25 --test-episodes 10

# Seguimiento y recolección
uv run python -m colab_runner --status --session exp25 --tail 25
uv run python -m colab_runner --logs --session exp25
uv run python -m colab_runner --attach --session exp25

# Ablaciones en una sola VM (un comando por línea, comentarios con #)
uv run python -m colab_runner --gpu L4 --batch ablations.txt --continue-on-error
```

Los logs (`*.jsonl`) y checkpoints (`*.pt`) se guardan en `runs/` (ignorado en `.gitignore`).

### Grabación de video (NES real, listo para blog)

Requiere `ffmpeg`. Captura *headless* a `60 fps` con escalado *nearest-neighbor* en C (`768×788` con barra HUD opcional), H.264 `yuv420p` + `+faststart`:

```bash
uv run python scripts/record_gameplay.py \
  --checkpoint runs/<checkpoint>.pt \
  --seed 1254 --level 18 --max-lines 230 \
  --two-ply --top-k 16 --two-ply-prior-weight 1.0 \
  --output assets/maxout.mp4
```

Opciones útiles: `--no-hud`, `--speed 2.0`, `--encoder h264_videotoolbox --reencode` (captura por hardware en Apple Silicon y recomprime con `libx264`).

## Referencias

- [gym-tetris](https://github.com/Kautenja/gym-tetris)
- [NES Tetris RAM Map](https://datacrystal.romhacking.net/wiki/Tetris_(NES):RAM_map)
- [PyTorch MPS backend](https://pytorch.org/docs/stable/notes/mps.html)
- [PufferLib](https://puffer.ai/)
