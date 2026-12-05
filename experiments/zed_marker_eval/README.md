# 单目 Marker 曲面重建精度评测（FoundationStereo 稠密结果作为精标准）

本目录基于 **ZED Mini（SN12805304，HD2K `2208×1242`）** 自标定双目系统，以 **FoundationStereo `ViT-L`** 稠密重建结果作为精标准（GT），评测仓库单目 Marker 曲面重建算法（`SurfaceModel`）在**标准尺寸 `8×6` 标定板（模板 `15.0 × 42.0 mm`）**上的重建精度。

## 1. 坐标系与三项评测指标定义

- **统一坐标系与深度方向**：全部结果统一在**左目校正相机坐标系**下定义（原点位于左目校正光心，`+X` 向右、`+Y` 向下、`+Z` 沿左目校正光轴水平向前、垂直于左目校正成像平面，单位 `mm`）。
  - FoundationStereo 稠密深度 $Z_{\text{FS}}(u, v) = f_x B / d(u, v)$ 与单目曲面经同一像素射线求交得到的 $Z_{\text{mono}}(u, v)$ 均沿**左目校正相机光轴（`+Z` 轴）**度量，即曲面点到左目校正像平面的垂直距离。
- **评价区域**：48 个 marker 构成的凸包内域 $\Omega_{\text{hull}}$；计算逐像素局部法向时在 $\Omega_{\text{hull}}$ 内向内收缩 `5 px`。
- **三项指标与相对精度定义**（`Std` 为样本标准差 `ddof=1`，`P95` 为绝对误差 95 分位，相对精度 $= (1 - \text{误差} / \text{GT 参考量程}) \times 100\%$）：
  1. **绝对深度误差**：$e_Z = Z_{\text{mono}} - Z_{\text{FS}}$（`mm`），GT 参考量程为精标准中位绝对深度 $Z_{\text{FS, med}}$。
  2. **去平移纯深度起伏误差**：$\tilde{e}_Z = e_Z - \text{mean}(e_Z)$（`mm`），GT 参考量程为精标准曲面深度起伏跨度 $\Delta Z_{\text{FS}} = P_{99}(Z_{\text{FS}}) - P_1(Z_{\text{FS}})$。
  3. **局部法向角精度**：$\theta_n = \arccos(\mathbf{n}_{\text{mono}} \cdot \mathbf{n}_{\text{FS}})$（`°`），GT 参考量程为精标准曲面法向最大偏转跨度 $\Delta\theta_{\text{FS}}$。

## 2. 两个形貌实测结果

### 2.1 形貌一：浅弯曲圆柱面（竖置，距相机 `23.6 cm`，当前 `data/` 存档）

| 指标（精标准参考量程） | RMSE（相对精度） | Std | P95（相对精度） |
|---|---:|---:|---:|
| 绝对深度误差 $e_Z$（$Z_{\text{FS, med}} = 235.73\text{ mm}$，`23,253` 像素） | `1.035 mm`（**`99.56%`**） | `0.113 mm` | `1.174 mm`（**`99.50%`**） |
| 去平移纯深度起伏误差 $\tilde{e}_Z$（$\Delta Z_{\text{FS}} = 3.21\text{ mm}$，`23,253` 像素） | `0.113 mm`（**`96.49%`**） | `0.113 mm` | `0.205 mm`（**`93.60%`**） |
| 局部法向角误差 $\theta_n$（$\Delta\theta_{\text{FS}} = 24.36°$，`19,813` 像素） | `1.83°`（**`92.49%`**） | `0.87°` | `3.13°`（**`87.15%`**） |

### 2.2 形貌二：强曲率圆柱面（横置，`R ≈ 32 mm`，距相机 `27.1 cm`）

| 指标（精标准参考量程） | RMSE（相对精度） | Std | P95（相对精度） |
|---|---:|---:|---:|
| 绝对深度误差 $e_Z$（$Z_{\text{FS, med}} = 270.52\text{ mm}$，`17,887` 像素） | `1.761 mm`（**`99.35%`**） | `0.196 mm` | `2.108 mm`（**`99.22%`**） |
| 去平移纯深度起伏误差 $\tilde{e}_Z$（$\Delta Z_{\text{FS}} = 7.91\text{ mm}$，`17,887` 像素） | `0.196 mm`（**`97.52%`**） | `0.196 mm` | `0.357 mm`（**`95.49%`**） |
| 局部法向角误差 $\theta_n$（$\Delta\theta_{\text{FS}} = 72.18°$，`14,987` 像素） | `1.46°`（**`97.98%`**） | `0.73°` | `2.62°`（**`96.37%`**） |

## 3. 目录文件与复现

- 标定资产：[stereo_calibration.json](assets/stereo_calibration.json)、[stereo_calibration.yaml](assets/stereo_calibration.yaml)
- 脚本：[capture_zed.py](capture_zed.py)、[run_marker_mono.py](run_marker_mono.py)、[run_foundation_stereo.py](run_foundation_stereo.py)、[evaluate.py](evaluate.py)
- 结果：[evaluation_report.json](results/evaluation_report.json)、[marker_mono_summary.json](results/marker_mono_summary.json)、[marker_detection_left_rect.png](results/marker_detection_left_rect.png)、[fig1_depth_maps_on_board.png](results/fig1_depth_maps_on_board.png)、[fig2_cross_section_profiles.png](results/fig2_cross_section_profiles.png)

```bash
uv run python experiments/zed_marker_eval/capture_zed.py
uv run python experiments/zed_marker_eval/run_marker_mono.py
python experiments/zed_marker_eval/run_foundation_stereo.py
uv run python experiments/zed_marker_eval/evaluate.py
```
