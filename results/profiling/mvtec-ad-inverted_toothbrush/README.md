# Scientific Profiling and 100% CPU Comparison: `mvtec-ad-inverted_toothbrush`

## 1. Objective and Measured Protocol

- **Objective:** Compare the classical **x94 + ML** pipeline against **lightweight CNN** architectures under strict device parity (**CPU**), threads (`threads=1` primary), batch size (`batch_size=1` primary for embedded latency), and real samples.
- **CNN Checkpoints:** Reuses GPU-trained weights (`checkpoint.pt`); CPU re-evaluation verifies numerical parity against original metrics without retraining (detection quality is independent of training device).
- **Recorded environment:** CPU `Intel(R) Core(TM) i7-7700HQ CPU @ 2.80GHz` (4 physical cores / 8 logical), RAM 15.9 GB, OS `Windows-10-10.0.19045-SP0`, PyTorch `2.14.0+cu126`, NumPy `2.2.6`, scikit-learn `1.7.2`, seed `42`, commit `99bc026`.
- **Timing and statistics:** `time.perf_counter_ns()` with GC disabled (`gc.disable()`), `torch.inference_mode()`, pinned threads in PyTorch + BLAS/OpenMP (`threadpoolctl`) + `n_jobs`, median, IQR, p95, 95% bootstrap CI, and non-parametric Mann-Whitney U test.

## 2. Measured Findings: 100% CPU Comparison (Primary: `threads=1, batch=1`)

| Model | Family | Device | Params (model / desc) | F1 | ROC-AUC | T_prep / T_desc (ms) | T_model (ms) | **T_total median (ms)** | IQR (ms) | 95% CI (ms) | Throughput (img/s) | CPU Parity diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `lr_dot (x94)` | ml | cpu | 95 / 94 | 0.8000 | 0.9333 | 0.3443 (desc) | 0.0069 | **0.3511** | 0.1452 | [0.3503, 0.3517] | 2848.2 | - |
| `mlp_16_dot (x94)` | ml | cpu | 1537 / 94 | 0.6667 | 0.9000 | 0.3443 (desc) | 0.0123 | **0.3565** | 0.1452 | [0.3558, 0.3573] | 2804.7 | - |
| `dt (x94)` | ml | cpu | 9 / 94 | 0.3750 | 0.4944 | 0.3443 (desc) | 0.0998 | **0.4440** | 0.1815 | [0.4430, 0.4450] | 2252.3 | - |
| `lr (x94)` | ml | cpu | 95 / 94 | 0.8000 | 0.9333 | 0.3443 (desc) | 0.2509 | **0.5935** | 0.2164 | [0.5768, 0.6093] | 1685.1 | - |
| `ultra_tiny` | cnn | cpu | 1154 / 0 | 0.4444 | 0.4222 | 0.0376 (prep) | 0.7649 | **0.8027** | 0.1810 | [0.7984, 0.8310] | 1245.8 | 0.00e+00 |
| `knn (x94)` | ml | cpu | 7614 / 94 | 0.2857 | 0.8333 | 0.3443 (desc) | 0.4630 | **0.8096** | 0.0960 | [0.8071, 0.8265] | 1235.1 | - |
| `ds_cnn` | cnn | cpu | 12866 / 0 | 0.4444 | 0.3556 | 0.0376 (prep) | 1.8711 | **1.9084** | 0.7099 | [1.8758, 1.9656] | 524.0 | 0.00e+00 |
| `mobilenet_like` | cnn | cpu | 70786 / 0 | 0.4444 | 0.5889 | 0.0376 (prep) | 2.8955 | **2.9333** | 0.7289 | [2.8936, 3.0228] | 340.9 | 0.00e+00 |
| `tiny_resnet` | cnn | cpu | 77234 / 0 | 0.2857 | 0.4333 | 0.0376 (prep) | 3.2762 | **3.3142** | 0.9824 | [3.2424, 3.5469] | 301.7 | 0.00e+00 |
| `rf (x94)` | ml | cpu | 1508 / 94 | 0.2857 | 0.9889 | 0.3443 (desc) | 3.9952 | **4.3290** | 0.7655 | [4.2356, 4.4109] | 231.0 | - |
| `small_cnn` | cnn | cpu | 97650 / 0 | 0.4444 | 0.7000 | 0.0376 (prep) | 5.6991 | **5.7364** | 1.1057 | [5.6395, 5.8641] | 174.3 | 0.00e+00 |
| `tiny_cnn` | cnn | cpu | 23538 / 0 | 0.4615 | 0.6778 | 0.0376 (prep) | 5.8763 | **5.9141** | 0.4686 | [5.8542, 5.9808] | 169.1 | 0.00e+00 |
| `torchvision_mobilenet` | cnn | cpu | 1519618 / 0 | 0.4444 | 0.5000 | 0.0376 (prep) | 6.7401 | **6.7776** | 1.3929 | [6.5953, 7.0716] | 147.5 | 0.00e+00 |

## 3. Measured Stage Breakdown of the x94 Descriptor (`batch=1` vs E2E, backend `c_single_pass`)

- Active entropy backend: **`c_single_pass`** (requested: `auto`).
- Amortizable initialization (`build_entropy_plan` + LUTs): **10.4310 ms** (computed once).
- Numerical equivalence check (stages vs `compute_entropy_features + compute_asymmetry_features`): max abs diff = **0.000e+00**.
- Sum of stage medians: **0.4624 ms** vs formal E2E call: **0.2781 ms** (Python dispatch/allocation gap = **+0.1844 ms**, +39.9%).

| Stage | Scale | Median batch=1 (ms) | % of sum | Peak tracemalloc (KB) | Expected complexity (analytical) |
|---|---|---|---|---|---|
| `asymmetry_g2` | 2x2 | 0.1208 | 26.1% | 2.1 | `O(g^2*K) [4x3]` |
| `asymmetry_g8` | 8x8 | 0.1126 | 24.4% | 2.6 | `O(g^2*K) [64x3]` |
| `asymmetry_g4` | 4x4 | 0.1118 | 24.2% | 2.1 | `O(g^2*K) [16x3]` |
| `c_fine_hist` | 8x8 | 0.0556 | 12.0% | 1.9 | `O(H*W) [C99 fused quant+hist, H=W=128]` |
| `c_entropy_lut` | all | 0.0251 | 5.4% | 2.1 | `O(F_e*B) [C99 nlogn LUT, F_e=85]` |

## 7. Referencia Secundaria CUDA (Aislada, nunca mezclada en ranking CPU)

| Modelo CNN | Device | Batch | T_model mediana (ms) | Throughput (img/s) |
|---|---|---|---|---|
| `ultra_tiny` | cuda | 1 | 1.1291 | 885.7 |
| `ds_cnn` | cuda | 1 | 1.2532 | 798.0 |
| `tiny_cnn` | cuda | 1 | 0.7311 | 1367.8 |
| `mobilenet_like` | cuda | 1 | 2.2195 | 450.6 |
| `tiny_resnet` | cuda | 1 | 1.6955 | 589.8 |
| `small_cnn` | cuda | 1 | 1.4590 | 685.4 |
| `torchvision_mobilenet` | cuda | 1 | 9.4203 | 106.2 |
| `ultra_tiny` | cuda | 32 | 0.0439 | 22786.3 |
| `ds_cnn` | cuda | 32 | 0.2115 | 4729.1 |
| `tiny_cnn` | cuda | 32 | 0.2064 | 4845.8 |
| `mobilenet_like` | cuda | 32 | 0.2292 | 4362.5 |
| `tiny_resnet` | cuda | 32 | 0.1766 | 5662.3 |
| `small_cnn` | cuda | 32 | 0.2312 | 4325.3 |
| `torchvision_mobilenet` | cuda | 32 | 0.3656 | 2735.4 |

## 8. Separacion de Resultados Medidos vs Estimaciones Analiticas y Limitaciones

- **Medido empiricamente:** Todas las latencias (`ms`), IQR, p95, IC95% bootstrap, pruebas Mann-Whitney U, tiempos por etapa/capa (`perf_counter_ns`, `torch.profiler`), consumo `psutil` RSS, asignaciones `tracemalloc`, metricas de clasificacion y `FlopCounterMode` FLOPs de PyTorch.
- **Estimaciones analiticas (no equivalentes a MACs neuronales):** Los conteos de operaciones del descriptor x94 (indexacion LUT + incrementos enteros de histograma) y de clasificadores clasicos (comparaciones de arbol, producto punto LR, distancias kNN) se reportan con `ops_basis = analytical_estimate` para no mezclar ordenes de magnitud heterogeneos con `FlopCounterMode`.
- **Limitaciones:** Una CPU x86-64 de escritorio no reproduce jerarquias de cache SRAM, ausencia de FPU/SIMD AVX2 ni consumo energetico de un microcontrolador embebido (Cortex-M / RISC-V). El runtime de Python/NumPy/scikit-learn anade overhead de despacho fijo en `batch=1` medible por separado.

## 9. Recomendaciones Derivadas de los Datos

- **Perfil actual de x94 (`c_single_pass`):** `asymmetry_g2` concentra **26.1%** (0.1208 ms) del tiempo por etapas (E2E=0.2781 ms, gap de despacho Python/ctypes=+0.1844 ms); la piramide de histogramas ya opera en C99 en un solo paso.
- **Compromiso Pareto CPU (1 hilo, batch=1):** El pipeline mas rapido medido es `lr_dot (x94)` (**0.3511 ms**, F1=0.8000), mientras el maximo F1 lo obtiene `lr (x94)` (**F1=0.8000**, 0.5935 ms).

## Nota Metodologica (Variante Invertida — Short Descriptor Check)

Siguiendo el protocolo §10, las variantes invertidas ejecutan comparacion CPU completa (Fase A) y esta verificacion corta del descriptor x94 para confirmar empiricamente que la inversion fotometrica (`255 - x`) conserva el mismo perfil computacional (E2E mediana batch=1 = **0.2781 ms**, staged sum = **0.4624 ms**).
