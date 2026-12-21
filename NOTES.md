# Notas técnicas, gotchas e ideas de experimentación

Referencia viva de trampas encontradas, detalles de hiperparámetros y palancas a probar en Tetris RL.

## Gotchas de NES Tetris (entorno y controles)

- **Botones *edge-triggered* (`A`/`B`):** rotar solo ocurre en el frame de transición `0 -> 1`. Repetir `A` en pasos consecutivos mantiene el botón presionado y el NES ignora las repeticiones hasta ver un frame sin `A`.
- **DAS (*Delayed Auto Shift*) en `left`/`right`:** al presionar `left`/`right` la pieza se mueve 1 columna; si el botón sigue presionado, el NES congela el movimiento horizontal durante **16 frames** (8 pasos con `frame_skip=2`) antes de empezar a deslizar cada 6 frames.
- **Consecuencia en evaluación `argmax` (PPO):** si la política aún tiene entropía alta, el muestreo estocástico suelta botones de forma natural entre pasos, pero `argmax` repite la misma acción en bucle, dispara el bloqueo de `A`/`B` o el retardo de DAS, y hace que `test` greedy se vea artificialmente peor que `train`.
- **Dinámica ligeramente no-Markoviana con `frame_stack`:** aunque `frame_stack=4` muestra movimiento, la red no ve el estado del botón del paso anterior (no distingue si `left` viene presionado o suelto).
- **Aperturas de RNG en NES Tetris:** el LFSR en `0x0017:0x0019` sortea `(current_piece, next_piece)` en un solo frame tras el reset (`17/49` pares posibles); es comportamiento nativo del ROM.
- **Transición de *spawn* tras *line clear* en `TetrisPlacementEnv`:** el ROM pone `play_state = 1` (`0x0048`) y el nuevo `ori` (`0x0042`) **antes** de resetear `(x, y)` (`0x0060`, `0x0061`) a `(5, 0)`. `_wait_for_active_piece()` debe exigir `play_state == 1 and x == 5 and y <= 1 and 0 <= ori < len(PIECE_OFFSETS)` para no alimentar al BFS con las coordenadas viejas de la pieza recién fijada (provocaba falsos *game over* cerca de `56–66` líneas en evaluación NES real).
- **`FrameSkip` y gravedad fija al subir de nivel (`level 10–16+`):** `TetrisPlacementEnv` usa `frame_skip=2` + `tap_release=True` (1 acción cada 2 frames ≈ `30 Hz`) y fija `_max_moves_per_drop = gravity_frames_for_level(level) // 2` al nivel inicial (`level=9` → `6 // 2 = 3`). Al pasar de `100` líneas en el NES real (`level 10–15`: `5–4` frames/fila; **`level 16–18`: `3` frames/fila**; `level 19+`: `2` frames/fila), el BFS y `SimTetrisPlacementEnv` siguen asumiendo la gravedad de `level=9`, así que las colocaciones lejanas o *tucks* dejan de ser alcanzables a tiempo en `level 16+`. Para *lineouts* largos hará falta actualizar `_max_moves_per_drop` dinámicamente con el nivel real (y/o bajar `frame_skip` a `1` en niveles altos).

## Gotchas de hiperparámetros (PPO y DQN)

- **Value clipping (`clip_coef=0.2`) en PPO con recompensas grandes:** al limpiar líneas (`+10` a `+160` en `survival_v3`), clipear el cambio del crítico a `±0.2` por update puede frenar su adaptación a saltos grandes de retorno. Vale la pena monitorear `v_loss` y probar `--no-clip-vloss` si el crítico tarda en seguir líneas.
- **Entropía en PPO (`ent_coef`):** con `6` acciones la entropía máxima es `ln(6) ≈ 1.79`. Con `ent_coef=0.02` y `120` updates (Exp. 9–10), la entropía apenas bajó a `1.68–1.71`. Para corridas largas (`500k–1M` pasos) bajar a `0.005–0.01`.
- **Decay lineal de `lr` en corridas cortas:** `lr` cae a `~0` al final del run; en el último update `approx_kl` y `clipfrac` parecen `0.0` aunque sí hubo aprendizaje en updates intermedios. Revisar `stats_history` completo en el JSONL, no solo `last_stats`.
- **Inicialización de `impala` en `ActorCriticNet`:** dejar Kaiming (default de PyTorch) en `ImpalaConvSequence` (estándar en CleanRL/Procgen para bloques residuales) y ortogonal (`std=0.01` / `1.0`) en las cabezas `actor`/`critic`.
- **Evaluación de `final.pt` vs `best.pt`:** `main.py` y `train_ppo.py` evalúan los pesos finales en memoria (`final.pt`), no `best.pt`. Además `best.pt` se guarda por un solo episodio ruidoso de entrenamiento.

## Gotchas de reward shaping (`survival_v*`)

- **Tensión fundamental de heurísticas densas:**
  - Si dominan las penalizaciones (`holes`, `agg_height`, `bumpiness`, `time_penalty`) → *reward hack* de morir rápido o apilar una columna central limpia (`v1`, `v2`, `v4`).
  - Si dominan los términos positivos (`row_potential`, `lock_bonus`) con `holes` débil → tableros sucios con `50–67` huecos (`v3`).
- **Telescoping en *game over*:** los deltas `Φ(s') - Φ(s)` se cancelan a lo largo del episodio salvo el valor final `Φ(s_T)`. Si `Φ` es negativo, morir pronto ahorra penalización; si `Φ` es positivo, sobrevivir siempre paga más siempre que no se premie crear huecos.

## Ideas a probar

1. **Tap-release en `FrameSkip`:** para acciones de toque (`A`, `B`, `left`, `right`), presionar el botón en el frame 1 y enviar `NOOP` en el frame 2 (manteniendo `down` continuo). Hace cada decisión 100% determinista (1 paso = 1 columna o 1 rotación) sin DAS ni botones pegados, y sigue siendo control legal del NES.
2. **Evaluación dual en `train_ppo.py`:** reportar `test` tanto estocástico como greedy (y opcionalmente sobre `best.pt`).
3. **Shaping basado en características tipo Dellacherie / huecos más limpios:** combinar `row_potential` solo sobre filas sin huecos (o penalizar `max(0, Δholes)` con un `lock_bonus` que haga rentable solo colocar piezas limpias) + `row_transitions` / `col_transitions`.
4. **Control a escala en PPO (`500k–1M` pasos, `ent_coef=0.008`):** validar si PPO converge con suficientes updates antes de rediseñar todo.
5. **Horizonte de GAE (`--num-steps 256`):** rollouts más largos para capturar más *locks* y limpiezas dentro de cada ventana de actualización.
6. **Macro-acciones (planificación por colocación `(col, rot)`):** reduce `~30–40` decisiones por pieza a `1` decisión por pieza, traduciendo la colocación elegida a una secuencia de botones NES (compatible con juego en vivo, pero cambia el problema de control puro a planificación).

## Notas de literatura y estabilidad (Afterstate RL)

- **Bitboards:** representar el tablero `20×10` empaquetado en enteros de 64 bits para hacer colisiones y limpieza de líneas con operaciones bitwise (`~50×` más rápido). Solo se vuelve cuello de botella si pasamos a *playouts* profundos (`3-ply+`) o `Afterstate PPO` masivo.
- **Tríada mortal (*off-policy + bootstrapping + aproximación no lineal*):** cuando una red estima valores futuros usando sus propias predicciones como objetivo (`TD`) sobre datos viejos (`replay buffer`), los errores se realimentan sin garantía de convergencia (en Exp. 18, `max_q` subió a `22.19`). Salir de ella = quitar *off-policy* (`Afterstate PPO`) o reducir *bootstrapping*.
- **2-ply vs `3-ply+` / *beam*:** similar a búsqueda en ajedrez pero alternando **acción del jugador → *chance node* del RNG**. Más allá de 2-ply el factor de ramificación crece `×7` por pieza desconocida, así que requiere poda (*beam*) o *playouts* estocásticos rápidos.
- **Reward `nes` vs supervivencia limpia:** en `94,030` piezas (Exp. 16 + 18) hubo **`0` tetrises** y solo **`1` triple**, con `first_hole_pc = 1.2–4.0` y `mid_holes = 20–28`. El `+2.0` por *single* inmediato eclipsa el `+0.01` por pieza limpia, empujando hacia *burns* sucios. Después de validar `Afterstate PPO` con el reward actual, el siguiente eje de prueba es un objetivo puro de supervivencia/longevidad.
- **Tricks de estabilidad para `value networks`:** `HL-Gauss` (ICML 2024: clasificación en bins con suavizado gaussiano en lugar de regresión; implementado en `AfterstatePPOAgent` vía `--critic-mode hl_gauss`, con bias inicial centrado en `0.0` para no arrancar en el punto medio del rango `[v_min, v_max]`), `LayerNorm` en los *heads*, *Clipped Double-V*, *weight decay* y *data augmentation* por espejo horizontal (`fliplr` + `L↔J`, `S↔Z`, solo para evaluar $V(s', \text{next})$ porque las rotaciones/paredes del NES no son 100% simétricas).
- **Por qué no se normaliza `V()` por batch:** normalizar los retornos `(ret - mean) / std` en cada batch rompe las unidades de `V(s')` (deja de coincidir con `imm1 + γ·V(s'')` en `2-ply`). En vez de eso, usar recompensa escalada por constante, PopArt o `HL-Gauss`.
