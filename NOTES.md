# Notas técnicas, gotchas e ideas de experimentación

Referencia viva de trampas encontradas, decisiones clave de diseño y frentes abiertos en Tetris RL. El histórico detallado está en `EXPERIMENTS.md`.

## Gotchas de NES Tetris (entorno y controles)

- **Botones *edge-triggered* (`A`/`B`):** rotar solo ocurre en la transición `0 -> 1`. Repetir `A` en pasos consecutivos mantiene el botón presionado y el NES ignora las repeticiones hasta ver un frame sin `A`.
- **DAS (*Delayed Auto Shift*) en `left`/`right`:** al presionar `left`/`right` la pieza se mueve 1 columna; si sigue presionado, el NES congela el movimiento horizontal durante **16 frames** antes de deslizar cada 6 frames.
- **Aperturas de RNG en NES Tetris:** el LFSR en `0x0017:0x0019` sortea `(current_piece, next_piece)` en un solo frame tras el reset (`17/49` pares posibles); es comportamiento nativo del ROM.
- **Transición de *spawn* tras *line clear* en `TetrisPlacementEnv`:** el ROM pone `play_state = 1` (`0x0048`) y el nuevo `ori` (`0x0042`) **antes** de resetear `(x, y)` (`0x0060`, `0x0061`) a `(5, 0)`. `_wait_for_active_piece()` exige `play_state == 1 and x == 5 and y <= 1 and 0 <= ori < len(PIECE_OFFSETS)` para no alimentar al BFS con coordenadas viejas.
- **BFS a 30 Hz exactos en `lvl 18`, `19–28` y `29+`:** el límite físico de *rolling* / tap+release en NES NTSC es 30 Hz (`gravity_frames / 2` mov/fila: `1.5` en `lvl 18`, `1.0` en `19–28`, `0.5` en `29+`). `enumerate_placements(..., gravity_frames=...)` usa un reloj de frames exacto (compensando el 1 frame de latencia de input en `TetrisPlacementEnv` con `_ACT_NOOP` + `frames_on_row`), verificado `879/879` (`100%`) vs. NES real.
- **Latencia en tiempo real: ARE (`1-ply`) vs. frame de *spawn* (`2-ply`) en `lvl 29`:** tras fijar una pieza hay **10–18 frames de ARE (~167–300 ms)** donde `NEXT` ya es visible; **`1-ply`** (`~10.8 ms/pieza` en `Sim`) cabe sobrado sin perder frames. En cambio, la nueva `NEXT` aparece en el **frame exacto de *spawn***, así que **`2-ply`** (`~64 ms` en MPS con `top_k=16`) perdería **~4 frames (~4 filas en `lvl 29`)** antes del primer input. En `TetrisPlacementEnv` / `Sim` esto queda oculto porque el emulador se pausa mientras Python/GPU calcula.

## Notas de diseño y estabilidad (`Afterstate RL`)

- **Tríada mortal (*off-policy + bootstrapping + aproximación no lineal*):** en `Afterstate` Q-learning con *replay buffer*, los errores TD se realimentan sin garantía de convergencia. Salir de ella implica quitar *off-policy* (`Afterstate PPO`) o reducir *bootstrapping*.
- **Por qué no se normaliza `V()` por batch:** normalizar `(ret - mean) / std` por batch rompe las unidades de `V(s')` (deja de coincidir con `imm1 + γ·V(s'')` en `2-ply`). Usar escala constante, `PopArt` o `HL-Gauss`.
- **Techo de soporte en `HL-Gauss` (`hl_v_max`):** si `hl_v_max` queda por debajo del retorno descontado real en partidas largas, el crítico satura el último bin y pierde señal entre *burns* y Tetrises. Con `nes_score` (`line_weight=1.0`), `[-10, 600]` con `101` bins deja margen amplio sin saturación.
- **Combinar actor y crítico en `2-ply`:** los `logits` de PPO solo están calibrados entre colocaciones hermanas del mismo estado (`log_softmax`), no entre dos tableros hoja $s''_A$ y $s''_B$ de distintas ramas $a_1$. Lo matemáticamente válido en `2-ply` es agregar el *prior* del actor en la raíz (`+ β · log π(a1)`), no sumar `logit(s'')` crudo entre ramas.
- **Condicionamiento por nivel en inferencia real:** pasar solo información visible en el HUD: `LEVEL` (`min(level, 29) / 29.0`) y velocidad derivada de forma determinista de `LEVEL`. Nunca pasar estado oculto de RAM (LFSR, contadores de DAS/ARE).
- **Por qué se entrena en `1-ply` y `2-ply` se deja para inferencia:** en `mps`, `2-ply` con `top_k=16` tiene piso de `~50–60 ms/pieza` (`encode_boards` en `fp32` domina `~82%`; `fp16` empeora y ya está ~85% saturado). Meterlo en el *rollout* multiplicaría el tiempo de pared `~5–8×`.
- **Por qué `1L = 0` desde cero no funciona (*bootstrapping*):** durante las primeras `~30k` piezas el agente solo descubre `1L` y `2L`; quitar `1L` desde el inicio corta la señal densa de supervivencia. Alternativas limpias: *warm-start* (`--resume`) + bajar `ent_coef`, o presupuesto finito de líneas (`max_lines`) con `nes_score`.
- **2-ply vs `3-ply+` / *beam*:** alterna acción del jugador → *chance node* del RNG. Más allá de `2-ply` el factor de ramificación crece `×7` por pieza desconocida, así que requiere poda (*beam*) o *playouts* estocásticos rápidos.
- **Tricks de estabilidad pendientes para `value networks`:** `LayerNorm` en los *heads*, *Clipped Double-V*, *weight decay* y aumento por espejo horizontal (`fliplr` + `L↔J`, `S↔Z`, solo para evaluar $V(s', \text{next})$ porque las rotaciones/paredes del NES no son 100% simétricas).

## Gotchas heredados (PPO / DQN *pixel-level* y shaping)

- **Evaluación `argmax` en PPO *pixel-level*:** si la entropía sigue alta, `argmax` repite acciones en bucle y dispara bloqueo de `A`/`B` o retardo de DAS; además `frame_stack=4` es ligeramente no-Markoviano (no ve el estado del botón del paso previo).
- **Value clipping (`clip_coef=0.2`) con recompensas grandes:** clipear el cambio del crítico a `±0.2` por update puede frenar su adaptación a saltos de *line clears* (probar `--no-clip-vloss` si `v_loss` se rezaga).
- **Entropía y *lr decay* en PPO:** con `6` acciones, `ent_max = ln(6) ≈ 1.79` (`ent_coef=0.005–0.01` para corridas largas). Si `lr` decae linealmente a `~0`, revisar `stats_history` completo en el JSONL y no solo `last_stats`.
- **`final.pt` vs `best.pt`:** `train_dqn.py` y `train_ppo.py` evalúan los pesos finales en memoria, no `best.pt` (que se guarda por un solo episodio ruidoso).
- **Reward shaping denso (`survival_v*`):** si dominan penalizaciones → *reward hack* de morir rápido; si dominan bonos positivos con `holes` débil → tableros sucios. Por *telescoping*, los deltas `Φ(s') - Φ(s)` se cancelan salvo `Φ(s_T)` en *game over*.

## Ideas a futuro

Con entrenamiento `1-ply` rápido en L4 (`~456 pcs/s`, `~1.7 CU` por `1M` piezas en `Exp. 25b` con `rust N=16` + `--fast-cuda`) y BFS bitboard nativo en Rust (`tetris_rs`), los frentes abiertos son (evaluando 1 variable a la vez):

- **Entrenamiento con búsqueda (`2-ply` en el loop):**
  - **Destilación / Policy Iteration (`2-ply → 1-ply`):** recolectar datos con `2-ply` (con `prior_weight` estilo Gumbel) y entrenar la red `1-ply` para imitar su política/valor; mantiene inferencia `1-ply` dentro del ARE del NES real (`167–300 ms`) sin perder frames en `lvl 29`.
  - **Targets de valor mejorados por `2-ply`:** entrenar `V` con `max_a2 (r + γ V(s''))` o *expectimax* exacto sobre la distribución 1-reroll de la 3ª pieza (menor varianza que rollouts estocásticos).
  - **`3-ply` con poda / beam (solo eval/análisis):** viable con `tetris_rs` (`<0.05 ms/call`) + GPU batcheada.
- **Arquitecturas y representación:**
  - **Escalar `KataGoAfterstateNet`:** probar `c=128/192`, `b=6–10` y cabezas MLP más ricas preservando el reuso `×7` de `2-ply`.
  - **Contexto dentro del backbone (`FiLM` / `AdaGN`):** inyectar `level_feats` (y opcionalmente `next_piece` en entrenamiento puro `1-ply`) dentro de los bloques residuales.
  - **Híbrido `ResNet + Row-Transformer`:** 20 tokens (1 por fila), atención `20×20` casi gratuita en GPU y campo receptivo vertical directo para pozos profundos.
  - **Canales espaciales observables adicionales:** planos derivados del tablero visible (densidad por fila, mapa de huecos/altura/pozo), manteniendo `100%` legalidad sin RAM oculta.
  - **Simetría horizontal (espejo) en `V(s', next)`:** `fliplr` + swap `L↔J`, `S↔Z` solo como regularización/aumento del crítico.
  - **Normalización con batches grandes:** comparar `GroupNorm` vs `LayerNorm`/`RMSNorm`/`BatchRenorm` con batches de `1,000+` tableros.
- **Objetivo de RL y rigor experimental:**
  - **Corridas largas (`1M–5M` piezas):** con el *maxout* (`999,999` en `lvl 18`) y `~58%` TRT ya alcanzados en `Exp. 25b`, empujar `tetris_rate` a `65–75%+`, consistencia de *maxout* y supervivencia en *killscreen* (`lvl 29+`).
  - **Múltiples seeds en `--batch` y evaluación masiva (`50–100` eps en `Sim`):** separar mejoras reales de ruido antes de confirmar en NES real.
  - **Curriculum y exploración:** schedules de `ent_coef`, mezcla adaptativa `lvl 18/19/29` y ajuste de `PopArt` / soporte de `HL-Gauss`.
  - **`--lvl19-prob` + abrir `--max-lines` (> `230`) para transición a *killscreen*:** `--ks-prob` (arranques en `lvl 29` desde tablero vacío, `~62` piezas/ep) aporta poca señal estratégica. En cambio, `start_level=19` mantiene `2` frames/fila (`1.0` mov/fila) desde la pieza 1 y llega a `lvl 29` en la misma línea `230` (`first_transition=140`). Probar una mezcla moderada (p. ej. `--lvl19-prob 0.25`, `--ks-prob 0.0` o `0.05`) combinada con subir/quitar `--max-lines 230` (`300` o `None`) para entrenar explícitamente la transición real `28 → 29` con stack sucio y evitar que siga jugando tan conservador a *lineouts*.
