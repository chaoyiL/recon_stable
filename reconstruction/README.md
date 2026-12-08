# 单图整体与局部重建

`surface_reconstruction/` 提供 marker 检测、跟踪与整体曲面拟合，`pipeline.py` 串联单图流程，`recon.py` 提供统一命令 `recon`。
`local_recon.py` 保留离线局部求解、输入校验和结果保存；`viewer.py` 负责结果预览。

## 运行时模型

局部法向标定只有一种运行时模型：`mlp8`。

- 输入：有符号线性 RGB 色差 `ΔRGB`、材料坐标 `s,t`、当前整体接触面局部切基下的曲率 `k11,k12,k22`。
- 输出：两个无量纲局部坡度 `p,q`，再积分成沿参考面法向的位移（mm）。
- 每个可重建的 `mlp8` 模型必须在 metadata 中带 `background_model`，指向配对的 `BackgroundMLP`。
- 色差统一为 `观测线性 RGB − BackgroundMLP 预测背景`，声明 `rgb_residual_alignment=none`。

模型和配套材料网格由 `optical-train` 生成；`calibrate-norm` 已删除。

## 图像主链路

```bash
OPENBLAS_NUM_THREADS=1 uv run recon --image assets/pics/cap.npz
```

```text
reconstruction/
├── recon.py                  # 单图 CLI：uv run recon
├── pipeline.py               # 输入解析、参考几何、局部求解编排
├── get_surface.py            # 独立整体重建 CLI：uv run get-surface
├── recon_batch.py            # 指定 mlp8 模型/网格的批处理入口
├── local_recon.py            # 离线局部求解、输入校验与结果保存
├── viewer.py                 # NPZ 的三维曲面、位移和浮雕预览
└── surface_reconstruction/   # marker、跟踪、整体曲面算法
```

`recon` 使用 JAX CUDA。主机处理图像解码、marker 检测和低维曲面拟合；设备侧完成材料采样、曲率、BackgroundMLP、MLP8 和局部线性求解。`local_reconstruction.linear_solver` 可选 `lsmr`（默认）或 `spectral_pcg`；`lsmr` 在兼容设备上使用原生 CUDA float32 扩展，否则回退 JAX LSMR。

默认输出：

- NPZ：`reconstruction.output_dir/pc/<图片名>_local_result.npz`
- 预览 PNG：`assets/reconstruction/pics/<NPZ 名>.png`

`--fast-output` 写未压缩 NPZ 并跳过 PNG；`--show` 打开预览；`--output` 指定 NPZ 路径。

## 固定输入与处理流程

```yaml
normal_calibration:
  method: mlp8
  lut_dir: lut
reconstruction:
  reference_image: assets/reference_flat.npz
  calibration_file: assets/optical_anno_precise_offset_8p33_core065_merged_20261203/models_all/lut/normal_lut.npz
  output_dir: assets/reconstruction
  match_surface_aspect: true
contact_surface:
  offset_mm: 8.33
```

配置路径相对配置文件解析，命令行路径相对工作目录解析。显式 `calibration_file` 优先；省略时从 `normal_calibration.method` 对应的 `lut/mlp8/current.json` 选择同版本模型和网格。参考图、材料网格和模型可分别用 `--reference-image`、`--material-grid`、`--calibration` 覆盖。

1. 参考图初始化 marker ID，并拟合固定的参考整体曲面；它用于建立冻结材料坐标图和 marker 模板。
2. 当前图恢复 marker ID，拟合当前整体曲面，再沿单位法向应用 `contact_surface.offset_mm` 得到接触面。
3. 参考和当前接触面在同一材料网格上计算 XYZ 与 UV，并分别采样当前图与 BackgroundMLP 背景。
4. 色差 `观测 − 预测背景` 与 `st`、当前整体曲率一起送入 MLP8，得到坡度。
5. 局部方程等权使用有效颜色方程，在几何外边界和紧邻内层施加零位移，解出 `xyz_out = xyz + displacement * normal`。

参考图保留在流程中的唯一光度职责是训练阶段的配对；重建阶段不再用“观测 − 参考图”计算色差。

## 离线局部链路

`reconstruct_from_input(data, calibration, settings)` 供评估和实验直接调用。输入必须提供：

| 字段 | 形状/含义 |
|---|---|
| `xyz` | `rows × columns × 3`，mm，当前接触面 |
| `color_residual_grid` | `rows × columns × 3`，观测减 BackgroundMLP 的原始色差 |
| `photometric_valid_mask` | `rows × columns`，光度有效 |
| `st` | `rows × columns × 2`，材料弧长坐标 |
| `valid_mask` / `geometry_valid_mask` | 可选几何 mask |
| `contact_offset_mm` | 与模型 metadata 一致 |

`reconstruct_from_input` 不再接受观测/参考图现算色差；调用方先用 `OpticalPair.residual` 得到 `color_residual_grid`。

## 求解与边界

- 未知量为每个内部材料点的法向位移。
- 几何外边界及紧邻内层固定为零位移，`boundary_mask` 标记。
- marker 等内部光度孔洞按物理邻距建立连续性，输出 `inferred_mask`。
- `screened_poisson_lambda_per_mm2` 是弱筛选泊松阻尼；显式传入 `trusted_no_contact_mask` 时再叠加零位移软锚定。
- `spectral_pcg` 与 `lsmr` 使用同一方程，各自保留收敛判据。
- 置信度字段只作诊断，不参与求解和预览。

求解网格默认按当前曲面实际长宽比确定，长边取 `material_coordinates.observation` 的较大维度；`match_surface_aspect: false` 时固定 observation 行列数。

## 独立整体重建

```bash
uv run get-surface --config config.yaml --image input.png --output overall.npz
```

默认输出 marker 下曲面；`--contact-surface` 输出按配置偏移后的接触面。`get-surface` 在 observation 网格上输出 `curvature_grid_per_mm`、`curvature_valid_mask` 和曲率平滑半宽，供训练和诊断使用。

## 模型训练

```bash
uv run optical-train --annotation-run 'optical_anno/assets/20261129_recalib/通过' \
  --annotations 'optical_anno/assets/20261125/通过/regions.yaml'
```

`optical-train` 训练并保存配对的 `BackgroundMLP` 与 `mlp8`，同时写入材料网格、坐标图、验证报告和模型 metadata。背景使用接缝平滑曲率，MLP8 使用当前整体曲率。

整体曲面和 marker 的调试说明见 [surface_reconstruction/README.md](surface_reconstruction/README.md)。
