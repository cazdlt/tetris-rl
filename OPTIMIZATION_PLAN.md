# Plan de optimización (local + remoto NVIDIA) y hoja de ruta

Documento vivo para maximizar throughput de entrenamiento y evaluación tanto en **local** (`Apple M1`, 8 cores, 8 GB RAM, `mps`) como en **remoto Colab** (`T4`/`L4`/`G4`/`A100`/`H100`, CUDA), manteniendo una base de código limpia y unificada.

> **Restricción operativa actual:** hay un entrenamiento local activo en la M1 (8 cores, 8 GB RAM). **Todas las pruebas y benchmarks se corren en remoto (Colab)** hasta que ese run termine — no lanzar benchmarks ni pools multiproceso locales para no competir por CPU/MPS/RAM ni contaminar tiempos ni provocar swap. Descargar resultados remotos en un subdirectorio o nombres separados (p. ej. `--output-dir runs/perf`) para no mezclar artefactos con el run activo.
>
> **Registro experimental obligatorio:** cada prueba o benchmark con resultados reales debe documentarse también en `EXPERIMENTS.md` (continuando la numeración tras `Exp. 23`, o como sub-serie `Exp. 24-perf`, etc.), incluyendo snapshot de hardware/software, config exacta, `bfs_ms/pc`, `rollout_pcs/s`, `update_ms/upd`, `total_pcs/s`, `VRAM/RSS`, `CU` consumidas, `pcs/CU`, paridad numérica y resultados negativos.

## Punto de partida medido

| Entorno | Referencia | Throughput | Cuello de botella dominante |
| --- | --- | ---: | --- |
| Local (`M1`, `mps`, `fp32`) | `Exp. 22–23` (`1-ply`, `82k` pcs) | `~28–30 pcs/s` | Rollout secuencial (`B ≈ 30`), sync `.cpu()` por pieza, BFS Python (`~1.055 ms/call`) |
| Local (`M1`, `mps`, `fp32`) | `2-ply` (`top_k=16`, `~370` hojas) | `~15–16 pcs/s` (`~64 ms/pc`) | `encode_boards` (`~53.5 ms`, `82%`), BFS (`~10.0 ms`, `17%`); `fp16` empeora (`58.1 ms`) |
| Remoto (`L4`, `cuda`, `fp32`) | `Exp. 23` smoke (`4,096` pcs) | `84.1 pcs/s` (`~3.0×` vs `mps`) | Mismo loop secuencial de 1 entorno, `for` Python en `update()`, kernel launches pequeños |

---

## 1. Posibilidades a probar YA (performance general: train + eval)

Ordenadas por impacto esperado sobre tiempo de reloj y riesgo de implementación.

### A. Aplicables a local (`M1 / mps`) **y** remoto (`NVIDIA / cuda`)

1. **Vectorizar `AfterstatePPOAgent.update()`** (`rl/agents/afterstate_ppo_agent.py`)
   - Problema actual: cada minibatch ejecuta `np.concatenate` + copia H2D y un `for local_k, idx in enumerate(mb_idx):` que lanza `log_softmax`, `exp` y `sum` por decisión individual antes de `torch.stack`.
   - Mejora: subir el rollout empaquetado (`uint8` → `float32`/`bf16` en el dispositivo) una sola vez por update y reemplazar el `for` por un tensor padded `(MB, K_max)` con máscara booleana (`log_softmax` vectorizado en una sola pasada).
   - Impacto local y remoto: elimina docenas de kernel launches por minibatch; en M1 mantiene `uint8` para no inflar los 8 GB de memoria unificada.

2. **Rollout multi-env con inferencia batcheada** (`train_afterstate_ppo.py`)
   - Problema actual: 1 solo `SimTetrisPlacementEnv` corre secuencialmente; la GPU procesa `B ≈ 30` tableros y se bloquea en `.cpu().numpy()` por cada pieza.
   - Mejora: mantener `N` entornos `Sim` activos y concatenar todos los tableros candidatos de las `N` decisiones en **1 solo forward GPU** (`B ≈ N × 30`).
   - Modo de ejecución limpio:
     - **En proceso** (`N` instancias de `SimTetrisPlacementEnv` en lista): cero overhead IPC y mínima RAM (ideal si el BFS es nativo/rápido o para `N=4–8` en M1).
     - **Multiproceso opcional** (`ProcessPool` / `Async` para paralelizar `enumerate_placements` en Python mientras el BFS siga en Python): `N=8–32` en Colab según `cpus=$(nproc)`, `N=2–4` en M1 (cuidar los 8 GB de RAM).
   - Beneficio extra: permite **evaluación batcheada** (`eval_episodes` corriendo los `15` eps de `Sim` en paralelo) tanto en train como en tests finales.

3. **Acelerar `enumerate_placements()` (BFS a 30 Hz)** (`rl/environments/placements.py`)
   - Situación actual: Python puro con `heapq` (`~1.055 ms/call` en `lvl 18`, techo duro `<950 pcs/s` por core CPU y `~17%` del tiempo de `2-ply`).
   - Opciones (evaluar de más simple a más rápida):
     - micro-optimizaciones en Python (`tuple` vs objetos, caches de `PIECE_OFFSETS` / rotaciones, evitar `.copy()` innecesarios).
     - Módulo nativo (**C/C++ vía `pybind11`/`ctypes`, Cython o Rust/PyO3**) con **bitboards** (`uint32[20]` o `uint64` empaquetado), preservando paridad `100%` contra la batería `879/879` del NES real.
   - **Nota sobre `numba`:** con Python `3.14` local conviene confirmar soporte antes de adoptarlo; un kernel pequeño en C o Rust evita atarse a versiones de Numba y además libera el GIL.
   - Impacto: `~20–50×` menos latencia de BFS (`<0.05 ms/call`), acelerando **local y remoto**, `1-ply` y `2-ply`, y permitiendo saturar una L4/H100 con pocos cores CPU.

4. **Reducción de overhead en `select_placement()` y `2-ply`**
   - Preasignar buffers pequeños / evitar `np.stack` redundantes cuando los tableros ya se pueden empaquetar al salir del BFS.
   - `2-ply` batcheado en evaluación (evaluar varias partidas en paralelo cuando el batch de 1 sola pieza no satura CUDA). En `mps`, 1 pieza (`~370` tableros) ya satura `~85%`; en L4/A100/H100, batchear `4–8` partidas juntas aprovecha mucho mejor la GPU.

### B. Específicas de NVIDIA (`L4` / `A100` / `H100`)

| Palanca | Dónde aplica | Estado / Riesgo | Notas clave |
| --- | --- | --- | --- |
| `torch.set_float32_matmul_precision("high")` (**TF32**) | `L4`, `A100`, `H100` (`T4` no) | Bajo riesgo, inmediato | Activar vía helper backend-aware; nulo en `mps`. |
| **`bf16` autocast** (`torch.amp.autocast("cuda", dtype=torch.bfloat16)`) | `L4`, `A100`, `H100` (`T4` no) | Bajo riesgo, probar vs `fp32` | Sin `GradScaler`, estable en RL. Rinde más al subir `B` o `channels >= 128`. *(En `mps` **no** usar `fp16` porque ya regresionó en profiling).* |
| **`Adam(..., fused=True)`** | `cuda` (`L4`, `A100`, `H100`, `T4`) | Bajo riesgo, inmediato | Reduce launches en cada step de optimizador. |
| **`channels_last` (NHWC)** | `cuda` con `Conv2d` + `bf16`/`TF32` | Bajo riesgo, medir | Puede ganar o empatar en `20×10` con `c=64`; probar también en `c=128+`. |
| **Batches grandes (`rollout_pieces` + `minibatch_size`)** | Principalmente `cuda` | Cuidar dinámica PPO | `mb` está en **decisiones** (`mb=64–128` ≈ `1,900–3,800` tableros). Subir `rollout_pieces` (`2048`/`4096`) junto con `mb` para no colapsar el número de gradient steps/update. |
| **`torch.compile`** | `cuda` (`mps` experimental/opcional) | Medio: shapes variables | `B = sum(K_i)` cambia en cada pieza. Usar `dynamic=True` (o `max-autotune-no-cudagraphs`) en `update()`, y **padding/bucketing a múltiplos fijos** (`64`/`128`) si se usa `mode="reduce-overhead"` (CUDA Graphs) en rollout. Compilación inicial `~15–60s`: descartar warmup al medir. |
| **`fp8` (`e4m3`/`e5m2`)** | **`L4` (`sm_89`) y `H100` (`sm_90`)** (`A100`/`T4` no) | Alto esfuerzo, bajo ROI en `c=64` | Requiere `torchao` o `Transformer Engine` / `torch._scaled_mm`. El overhead de cuantización/escala suele hacer `fp8` **más lento** en redes chicas (`20×10`, `c=64`). Solo evaluarlo si escalamos a `c >= 256` o bloques densos/atención grandes con `B >= 1024–4096` (y comparar costo CU/hr de `H100` vs `L4`). |
| **Kernels custom Triton / CUDA para la red** | `cuda` | No prioritario ahora | `Conv2d` + `GroupNorm` no son el cuello de botella actual; `torch.compile` ya fusiona la mayor parte. Reevaluar solo tras vectorizar `update()`, paralelizar rollouts y medir con `torch.profiler`. |

### C. Diseño limpio para maximizar local y remoto sin duplicar código

- Centralizar la selección de backend y flags en un helper pequeño (p. ej. `RuntimeConfig` en `rl/agents/vision.py` o módulo dedicado): `device`, `amp_dtype` (`none`/`bf16`), `tf32`, `fused_optim`, `channels_last`, `compile_mode`, `pad_multiple`.
- Exponer flags CLI explícitos en `train_afterstate_ppo.py` (`--num-envs`, `--env-backend {inproc,mp}`, `--amp {none,bf16}`, `--tf32`, `--channels-last`, `--compile {none,default,reduce-overhead,max-autotune-no-cudagraphs}`, `--fused-adam`, `--pad-to`), con un preset limpio `--fast-cuda` (sin activar nada inseguro en `mps`).
- Cero ramas `if device.type == "cuda"` repartidas por la lógica de RL/PPO.

---

## 2. Opciones que abre esto a futuro (mejoras en el juego)

Una vez que entrenar y evaluar sean `5–20×` más rápidos, cambian las restricciones de diseño:

### A. Entrenamiento con búsqueda (`2-ply` en el loop)
- **Hoy descartado por reloj:** en `Exp. 22b`, `2-ply` (`pw=1.0`) subió `tr` `7.5×`, `pts/L` `+46%` y `R%` `4×` sin reentrenar, pero costaba `~64 ms/pc` en `mps` (`5–8×` más lento que `1-ply`).
- **Qué se desbloquea con BFS nativo + GPU batcheada + `bf16`/`compile`:**
  1. **Destilación / Policy Iteration (`2-ply` → `1-ply`):** recolectar datos con `2-ply` (con `prior_weight` estilo Gumbel) y entrenar la red `1-ply` para imitar su política/valor. **Ventaja competitiva clave:** en NES real (`60 FPS`), `1-ply` cabe sobrado dentro del **ARE (`167–300 ms`)** sin perder frames, mientras que `2-ply` en `lvl 29` sí perdería `~4` filas esperando `NEXT` (`NOTES.md`).
  2. **Targets de valor mejorados por `2-ply`:** entrenar `V` usando `max_a2 (r + γ V(s''))` o targets `expectimax` exactos sobre la distribución 1-reroll de la 3ª pieza (menos varianza que rollouts estocásticos con `ent` alta).
  3. **`3-ply` con poda / beam (solo eval/análisis):** viable únicamente si el BFS baja a `<0.05 ms` en C/Rust y `encode_boards` corre batcheado en GPU rápida.

### B. Arquitecturas y representación
1. **Escalar `KataGoAfterstateNet`:** probar `c=128/192`, `b=6–10` y cabeza MLP más rica (`256` o 2 capas residuales en `actor_head`/`critic_head`) para mejorar la interacción `tablero + next_piece + level_feats` **sin perder** el reuso `×7` en `2-ply`.
2. **Inyección de contexto dentro del backbone (`FiLM` / `AdaGN`):** pasar `level_feats` (y opcionalmente `next_piece` en entrenamiento puro `1-ply`) dentro de los bloques residuales; medir el trade-off frente a perder el reuso `×7` de `2-ply`.
3. **Híbrido `ResNet + Row-Transformer`:** 20 tokens (1 por fila), atención `20×20` casi gratis en GPU y campo receptivo vertical directo para pozos profundos y preparación de Tetrises.
4. **Canales espaciales observables adicionales:** mantener `100%` legal (sin RAM oculta), pero probar planos extra derivados del tablero visible (ej. densidad por fila, celdas cubiertas/hueco, mapa de altura o pozo).
5. **Simetría horizontal (espejo) como regularización / eval:** probar `fliplr` + swap `L↔J`, `S↔Z` exclusivamente como aumento de `V(s', next)` (recordar `NOTES.md`: las rotaciones/paredes del NES no son 100% simétricas).
6. **Revisión de normalización con batches grandes:** comparar `GroupNorm` vs `LayerNorm`/`RMSNorm` vs `BatchRenorm` una vez haya batches de `1,000+` tableros.

### C. Objetivo de RL, presupuesto y rigor experimental
1. **Corridas mucho más largas (`500k–5M` pcs):** cruzar de sobra `max_lines=230` con `nes_score` para activar el presupuesto finito de líneas y presionar realmente `tetris_rate` hacia `40–70%+`.
2. **Múltiples seeds y ablaciones por tiempo de reloj:** correr 3 seeds por variante en una misma sesión `--batch` para separar mejoras reales de ruido.
3. **Curriculum y exploración:** schedules de `ent_coef` (alto al inicio para descubrir líneas, bajo al consolidar Tetrises), mezcla adaptativa `lvl 18 / 19 / 29` y ajuste de `PopArt` o resolución/soporte de `HL-Gauss`.
4. **Evaluación masiva y confiable:** subir evals periódicas y finales a `50–100` eps en `Sim` (y `2-ply` más rápido) antes de confirmar en NES real.

---

## 3. Plan de pruebas cortas (benchmark local + remoto)

Regla general: **un solo script de micro-benchmark** (ej. `bench_afterstate.py`) que reporte por separado `bfs_ms/pc`, `rollout_pcs/s`, `update_ms/upd`, `total_pcs/s`, `eval_2ply_ms/pc` y pico de memoria (`RSS` en CPU / `VRAM` en CUDA), **descartando warmup** (especialmente `torch.compile`).

En remoto, correr todo en **1 sola sesión L4** (`--batch` en `run_colab.py` para pagar un único `colab new` + `uv sync`).

### Fase 0 — Baseline y perfilado rápido (completada en L4 — ver `Exp. 24-perf` en `EXPERIMENTS.md`; repetir en M1 cuando termine el run local)
- [x] Snapshot de VM Colab: `nvidia-smi`, `cpus=$(nproc)`, RAM, versión exacta de `torch`/CUDA (`NVIDIA L4 23,034 MiB`, `12` vCPUs, `52 GiB` RAM, `torch 2.16.0+cu132`).
- [x] Medir desglose de 1 corrida corta (`rollout=1024`, `mb=32`, `c=64, b=4`): `86.9 pcs/s`, `bfs=1.187 ms/pc`, `roll=229.2/s`, `upd=7,320.8 ms`, `2-ply=30.88 ms/pc`, `VRAM=993.6 MiB`.

### Fase 1 — Vectorización `update()` + flags de precisión/compilación (completada en L4 — ver `Exp. 24-perf`)
- [x] **CPU / Remoto (`L4 / cuda`)** *(repetir en `M1 / mps` cuando se libere el equipo)*: validado `update()` vectorizado (`Conv2d` empaquetado + *scatter* `(MB, K_max)` + GAE multitrayectoria) con paridad numérica `atol=1e-5` en `fp32` (`smooth_l1` y `hl_gauss`).
- [x] **Remoto (`L4 / cuda`)**: matriz completa sobre `update()` con `mb ∈ {32, 64, 128}` y `rollout=2048` (`fp32`, `fused_adam`, `tf32`, `bf16`, `channels_last`, `compile(default)` y `compile(max-autotune-no-cudagraphs)`). Ganador: `bf16 + channels_last + compile(default)` a `mb=32` (`14,462 → 6,307 ms`, `2.29×`, `VRAM 577 MiB`).
- [x] Matriz resumida para red más grande (`c=128, b=6`, `mb=64`): `45,169 → 21,860 ms` (`2.07×`, `VRAM 5,310 → 2,825 MiB`).

### Fase 2 — Rollout multi-env batcheado (completada en L4 — ver `Exp. 24-perf`; `M1` diferido)
- [x] **Remoto (`L4`)**: `N ∈ {1, 4, 8, 16, 32}` (`inproc` y `mp`). Ganador: `mp N=16` (`883.3 roll/s`, `~5.0×` vs `N=1`; `N=32` regresiona). Combinado proyectado con Fase 1 (`compile=default` + `channels_last`, `mb=32`): `~237 pcs/s` (`~313k pcs/CU`).
- [x] Medido **`eval_episodes` batcheado** (`15` eps en paralelo, `1-ply`): `524.5 pcs/s`.
- [ ] **Diferido — Local (`M1`, 8 GB RAM)** *(cuando termine el run local)*: `N ∈ {1, 2, 4, 8}` en `inproc` vs `mp` (`N ∈ {2, 4}`), monitoreando RSS y `pcs/s`.

### Fase 3 — Prototipo de BFS rápido (`C/Rust/Cython`, **DIFERIDA** tras `Exp. 24-perf`)
- [ ] **Decisión tras Fase 2 en L4:** diferida para `1-ply` porque con `mp N=16` el rollout completo ocupa solo `26.9%` (`2.32 s`) frente a `73.1%` (`6.31 s`) del `update()` compilado. Reactivar solo al pasar a `2-ply` en entrenamiento o GPUs más rápidas (`A100`/`H100`).
- [ ] Gate obligatorio si se reactiva: pasar la batería adversarial + multi-seed (`lvl 9/18/19/29`, `879/879` vs NES real) con `0` discrepancias.

### Fase 4 — Sanity check de aprendizaje y decisión `L4` vs `A100` / `H100` (completada en L4 — ver `Exp24-sanity-fast-cuda` en `EXPERIMENTS.md`)
- [x] Correr la configuración ganadora durante `16,384` piezas (`Exp24-sanity-fast-cuda`, `--num-envs 16 --env-backend mp --fast-cuda --rollout-pieces 2048 --minibatch-size 32`): confirmado **`237.7 pcs/s` sostenidos** (`~313k pcs/CU`, `0.16 CU` totales) con `kl` (`0.0037–0.0176`), `ent` (`3.05 → 2.64`), `gn` (`0.38–2.37`), `vl` (`1.130 → 1.063`) y guardado/carga `_raw_net` estables.
- [ ] Evaluar **`fp8` / `H100` solo si**:
  - `L4` ya queda saturada en compute (`GPU util > 85%`) con `c >= 128–256` o en entrenamiento `2-ply` / `Row-Transformer`.
  - Si `GPU util` en `L4` sigue baja (`<60%`), subir a `A100`/`H100` **solo aumenta CU/hr sin acelerar**.
  - Medir siempre en **`pcs / CU` (piezas por unidad de cómputo)**, no solo `pcs/s`.

### Criterio de éxito para lanzar el experimento largo
- [x] Throughput real sostenido validado en `L4`: **`237.7 pcs/s`** en `1-ply` (`c=64, b=4`, `~2.82×` vs baseline L4 `84.1 pcs/s` y `~8.48×` vs M1 `28.0 pcs/s`; registrar `M1` local cuando se libere).
- [x] Paridad numérica (`atol=1e-5` en `fp32`) y estabilidad bajo `bf16 + compile` confirmadas en sanity check de `16,384` piezas (`Exp24-sanity-fast-cuda`).
- [x] Costo proyectado en `CU` para `500k–2M` piezas acotado y validado con `pcs / CU` (`~313k pcs/CU`, `~3.2 CU` / `~1.2 h` por `1M` pcs en L4).
- [x] Resultados (incluyendo hallazgos negativos y tabla comparativa) volcados en `EXPERIMENTS.md` (`Exp. 24-perf` + `Exp24-sanity-fast-cuda`).

---

## 4. Guía de orquestación para sesión Neon + swarm

Esta sección sirve como brief operativo para que una nueva sesión con **Neon** evalúe críticamente este plan y coordine un swarm por olas según los resultados reales de Colab.

### Qué revisar críticamente antes de despachar código
1. Orden real de impacto vs. esfuerzo: confirmar si vectorizar `update()` + rollout multi-env (`inproc` vs `mp`) + flags CUDA cubre `80%+` de la ganancia antes de invertir en BFS nativo o `torch.compile` con CUDA Graphs.
2. Complejidad de `torch.compile` con shapes variables (`B = sum(K_i)`): decidir si empezar con `dynamic=True` (más simple) y reservar `pad_to` + `reduce-overhead` solo si el profiler muestra *launch overhead* relevante en rollout.
3. Escala PPO al subir `minibatch_size`: definir regla explícita para escalar `rollout_pieces` / `lr` sin romper estabilidad frente a `Exp. 22–23`.
4. Alcance de compatibilidad local (`mps`): garantizar que `--fast-cuda` no cambie defaults ni comportamiento en `mps`, y que el código siga limpio sin ramas `if cuda` dispersas.
5. Criterio para pasar a mejoras de juego (Sección 2): solo abrir frentes de `2-ply` en train, `Row-Transformer` o `c=128+` / `H100` una vez documentada la línea base rápida de `1-ply` en `L4`.

### Restricciones compartidas para todos los workers
- **No tocar el entrenamiento local activo** (sin benchmarks pesados ni `mp` locales; no matar procesos; no sobrescribir checkpoints activos en `runs/`).
- **Ejecución remota:** usar `run_colab.py --batch ... --output-dir runs/perf` para pagar un solo arranque de VM y un solo `uv sync --frozen` por ola; confirmar parada de la VM (`colab stop`) al final.
- **Calidad y verificaciones:**
  - `uv run python ...` (nunca Python del sistema).
  - `uvx ruff format <paths>`, `uvx ruff check <paths>`, `uvx ty check <paths>` antes de cerrar cambios (en macOS dentro de sandbox, `uvx ruff` puede requerir ejecutarse fuera del sandbox).
  - No hacer `git commit` ni `git push` salvo pedido explícito del usuario.
- **Compatibilidad y exactitud:**
  - Preservar carga retroactiva de checkpoints `Exp. 19–23` en `AfterstatePPOAgent.load()`.
  - Cualquier cambio a `enumerate_placements()` debe pasar paridad `100%` contra NES real (`879/879` multi-seed + política real en `lvl 18`/`29`).
  - No agregar `numba` sin validar compatibilidad con Python `3.14` local y `3.13` remoto (`uv.lock`).
- **Higiene de Colab:** recordar que `run_colab.py` empaqueta `rl/`, `*.py`, `pyproject.toml` y `uv.lock`; si en Fase 3 se agrega un módulo nativo (C/Rust), actualizar `_build_repo_archive()` y el paso de build remoto en `run_colab.py` para compilarlo de forma reproducible en la VM.
- **Tracking:** volcar cada run/benchmark real en `EXPERIMENTS.md` con las métricas acordadas (incluyendo ablaciones que **no** mejoraron).

### Contratos mínimos para paralelizar sin conflictos
Acordar estos 3 contratos al inicio para que los workers editen archivos disjuntos:
1. **`RuntimeConfig`** (`rl/agents/runtime.py`): dataclass congelado con `device`, `amp` (`none`/`bf16`), `tf32`, `fused_adam`, `channels_last`, `compile_mode` (`none`/`default`/`max-autotune-no-cudagraphs`) y `to_dict()`, más `resolve_runtime_config(..., fast_cuda=...)`, `apply_backend_flags`, `autocast_context`, `format_board_tensor`, `prepare_module` (retorna `(raw_module, run_module)` para mantener `_raw_net` sin envolver en `save()`/`load()`/`optimizer` con `torch.compile`) y `make_adam`.
2. **Flags CLI en `train_afterstate_ppo.py`:** `--num-envs`, `--env-backend {inproc,mp}`, `--amp {none,bf16}`, `--tf32`, `--channels-last`, `--compile {none,default,max-autotune-no-cudagraphs}`, `--fused-adam`, `--fast-cuda` *(diferir `--pad-to` y `compile(mode="reduce-overhead")` hasta que los datos de Fase 2 lo justifiquen)*.
3. **Salida JSONL de `bench_afterstate.py`:** escrito en `runs/` para descarga automática por `run_colab.py`; una línea JSON por configuración con `name`, `device`, `gpu_name`, `cpus`, `channels`, `num_blocks`, `num_envs`, `env_backend`, `rollout_pieces`, `minibatch_size`, `amp`, `tf32`, `channels_last`, `compile_mode`, `bfs_ms_per_pc`, `rollout_pcs_per_s`, `update_ms_per_upd`, `total_pcs_per_s`, `eval_2ply_ms_per_pc`, `gpu_mem_mb`, `rss_mb`.

### Ajustes de diseño acordados
- **GAE multitrayectoria desde Ola 1:** `update()` acepta `list[RolloutStep] | list[list[RolloutStep]]` para no mezclar retornos/ventajas entre entornos.
- **Forward `Conv2d` empaquetado:** ejecutar la red sobre los tableros reales empaquetados (sin padding en `Conv2d`) y hacer *scatter* únicamente al tensor padded `(MB, K_max)` para `log_softmax`/entropía.
- **`torch.compile` sin acoplar serialización:** diferir `pad_to` + `mode="reduce-overhead"` hasta Fase 2; mantener `_raw_net` sin envolver para `save()`/`load()` y optimizador.
- **Rollout sin copias redundantes:** evitar doble `np.stack` en rollout; en modo `mp`, los workers conservan `last_placements` localmente y envían solo arrays NumPy compactos.
- **Regla explícita de escala PPO (Fase 4):** al variar `minibatch_size`, mantener comparable el cociente `rollout_pieces / minibatch_size` para preservar el número de gradient steps por update.

### Descomposición sugerida del swarm por olas

| Ola | Worker / Rol | Propiedad de archivos (disjunta) | Entregable y gate |
| --- | --- | --- | --- |
| **1 (paralela)** | `runtime-flags` | `rl/agents/runtime.py` + `OPTIMIZATION_PLAN.md` | **Completada.** `RuntimeConfig`, soporte `TF32`/`bf16`/`channels_last`/`fused_adam`/`compile` (`dynamic=True`) y `_raw_net` |
| **1 (paralela)** | `ppo-vectorize` | `rl/agents/afterstate_ppo_agent.py` | **Completada.** `update()` con GAE multitrayectoria, `Conv2d` empaquetado + *scatter* `(MB, K_max)`, `uint8` al device, scoring batcheado |
| **1 (paralela)** | `bench-harness` | `bench_afterstate.py` | **Completada.** Micro-benchmark con warmup descartado, streaming, desglose `BFS`/`rollout`/`update`/`2-ply`, VRAM/RSS y JSONL en `runs/` |
| **2 (tras Ola 1)** | `multienv-rollout` | `train_afterstate_ppo.py` | **Completada.** Rollout y `eval_episodes` multi-env (`inproc`/`mp`, `last_placements` local en workers, sin doble `np.stack`) + flags CLI |
| **2 (paralela)** | `verifier` | *(solo lectura + tests puntuales)* | **Completada.** Paridad numérica `fp32` (`atol=1e-5`), carga de checkpoints `Exp. 19–23`, `ruff`/`ty` |
| **3 (remoto)** | `colab-runner` | `run_colab.py` + `EXPERIMENTS.md` | **Completada (`Exp. 24-perf`).** Fases 0–2 en L4 (`38` rows, `~2.27 CU`), provisión Public API + `colab ls` REST, resultados y `pcs/CU` en `EXPERIMENTS.md` |
| **4 (condicional)** | `bfs-native` | módulo nativo + `rl/environments/placements.py` | **Diferida** tras `Exp. 24-perf` (`update()` domina con `73.1%` en `mp N=16`); reactivar solo con `2-ply` en train o `A100`/`H100` |
| **5 (condicional)** | `game-ideas` | según experimento elegido | `c=128/b=6`, `Row-Transformer` o destilación `2-ply → 1-ply` (1 variable a la vez, mismo presupuesto de reloj / `CU`) |

> **Selección de modelo en el swarm:** elegir el modelo deliberadamente por rol — usar modelos rápidos/livianos para tareas mecánicas (verificación `ruff`/`ty`, extracción de logs JSON, edición de tablas en `EXPERIMENTS.md`) y modelos de mayor razonamiento para revisión del plan, diseño del BFS bitboard/paridad exacta y diagnóstico de estabilidad PPO (`kl`, `gn`, `bf16`).

### Regla de cierre por ola
No pasar a la siguiente ola por intuición: el orquestador revisa el JSON real de `bench_afterstate.py` en Colab, actualiza la tabla de `EXPERIMENTS.md` y solo activa **Ola 4 (`bfs-native`)** u **Ola 5 (`H100`/`fp8`/nuevas redes/`2-ply` en train)** si los números de `pcs/s`, `GPU util` y `pcs/CU` lo justifican.
