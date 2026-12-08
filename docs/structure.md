# 当前仓库结构与主链路

> 核对日期：2026-12-08。当前运行时只支持 `BackgroundMLP + MLP8`；`calibrate-norm` 与 table/mlp3/mlp5/mlp6 已删除。

## 1. 主链路

```text
采集 capture
  → 相机标定 calibrate-camera
  → 参考图：marker 检测 + 参考整体曲面 + 冻结材料坐标图
  → 当前图：marker 跟踪/匹配 + 当前整体曲面
  → 接触面 Q + d·n
  → BackgroundMLP 预测无接触 RGB
  → ΔRGB = 观测 − 预测背景
  → MLP8 预测局部坡度
  → 局部线性求解位移
  → NPZ / 预览
```

运行时模型固定为 `mlp8`，每个模型 metadata 必须带 `background_model`。参考图仍用于 marker 初始化、参考曲面和材料坐标图；重建色差由 `BackgroundMLP` 预测，不来自参考图。

## 2. 入口与命令

| 命令 | 实现 | 用途 |
|---|---|---|
| `uv run capture` | `capture.py` | 相机预览、单帧和录像采集 |
| `uv run calibrate-camera` | `calibrate/calibrate_camera.py` | 单目相机标定 |
| `uv run calibrate-stereo` | `calibrate/calibrate_stereo.py` | 双目标定辅助 |
| `uv run get-surface` | `reconstruction/get_surface.py` | 独立整体曲面导出 |
| `uv run recon` | `reconstruction/recon.py` | 单图完整重建 |
| `uv run optical-train` | `optical_learning/train.py` | BackgroundMLP + MLP8 配对训练 |
| `uv run draw-contact-area` | `calibrate/draw_contact_area.py` | 接触区域标注 |

`calibrate-norm`、`local-recon`、`recon-local` 已删除。离线局部重建通过 `reconstruct_from_input` 调用，不再注册 CLI。

## 3. 坐标与接触面

- `a,b`：模板原生材料参数，单位 mm。
- `s,t`：参考曲面两族材料曲线的归一化累计弧长，`[0,1]²`。
- `uv`：含畸变的原图像素坐标。
- `xyz`：相机坐标系三维点，单位 mm。
- `p,q`：局部正交切基下的无量纲坡度。
- `k11,k12,k22`：局部切基下的曲率，单位 mm⁻¹。

marker 曲面 `Q(a,b)` 的单位法向 `n = (Q_a × Q_b)/|Q_a × Q_b|`，接触面 `Q_contact = Q + d·n`。`contact_surface.offset_mm` 对整体重建、法向训练和 `recon` 共用；模型、网格和输入 NPZ 都必须声明同一偏移。

冻结弧长图由 `utils/surface_coordinates.py` 建立，保存 `chart_id`、`domain_kind`、`parameter_bounds`、`st_table`、弧长和行列长度。重建网格默认按当前曲面实际长宽比确定，长边取 `material_coordinates.observation` 的较大维度。

## 4. 颜色与模型

### 4.1 颜色

相机输出 YUYV；OpenCV 展开为 BGR8 后，入口按 BT.709 逆曲线转为线性 RGB。`utils/color_difference.py` 的有符号色差为 `observed − reference`；重建链路的 `reference` 是 `BackgroundMLP` 的预测，不是参考图。

所有模型、样本和结果统一声明：

- `color_space=linear_rgb`
- `rgb_transfer_function=bt709`
- `rgb_residual_alignment=none`

`per_frame_channel_median_v1` 等旧色差约定在加载时拒绝。

### 4.2 BackgroundMLP

- 输入：`s,t,k11,k12,k22`。
- 编码：原始 `s,t` + 频率 `1,2,4,8` 的正弦/余弦，共 21 维；曲率按训练集标准化。
- 结构：`21 → 32 → 32 → 3`，ReLU，sigmoid 输出线性 RGB。
- 训练：按材料点观测次数的加权 RGB MSE；曲率使用 `background_curvature_smoothing_half_width_mm` 指定的接缝平滑。
- 推理：`optical_learning.background.BackgroundMLP.predict`；JAX 路径在 `utils/jax_optical_reconstruction.py`。

### 4.3 MLP8

- 输入：`ΔR,ΔG,ΔB,s,t,k11,k12,k22`。
- 结构：`8 → 32 → 32 → 32 → 2`，tanh 隐藏层，线性输出。
- 零色差锚定：推理时减去同位置、同曲率的零色差输出。
- 输出：局部坡度 `p,q`，不直接输出法向或位移。
- 当前部署模型：`assets/optical_anno_precise_offset_8p33_core065_merged_20261203/models_all/lut/normal_lut.npz`。

`utils/normal_mapping.py` 的离散表实现仅为 `physical_model/`、`sim2real_trial/` 历史代码保留，不属于当前运行时。

## 5. 局部重建

### 5.1 图像主链路

`reconstruction/recon.py` → `reconstruction/pipeline.py` → `reconstruction/accelerated.py`。

`GPUReconstructionSession` 要求 JAX CUDA，复用参考拟合、marker 模板、相机、按形状缓存的材料基、BackgroundMLP 参数、MLP8 参数和 JIT 函数。

逐帧流程：

1. 读入线性 RGB，保留编码 BGR8 供 marker。
2. 静态匹配恢复 marker ID，拟合当前整体曲面。
3. 生成 marker 光度 mask。
4. 按曲面长宽比确定求解网格。
5. 设备侧采样 XYZ、UV、RGB，计算局部几何和曲率。
6. `BackgroundMLP` 预测背景，计算色差。
7. MLP8 预测坡度，组装并求解局部方程。
8. 回读结果，保存 NPZ，按需生成预览。

### 5.2 离线局部链路

`reconstruct_from_input` 接收已组装的 NPZ/dict：

| 字段 | 约定 |
|---|---|
| `xyz` | `rows × columns × 3` mm |
| `color_residual_grid` | `rows × columns × 3`，观测减 BackgroundMLP |
| `photometric_valid_mask` | `rows × columns` |
| `st` | `rows × columns × 2` |
| `valid_mask` / `geometry_valid_mask` | 可选几何 mask |
| `contact_offset_mm` | 与模型 metadata 一致 |

调用方先用 `OpticalPair.residual` 计算背景残差；离线链路不再从观测/参考图现算色差。

### 5.3 方程与求解

未知量为每个内部材料点的法向位移 `d`。颜色方程由坡度给出，等权参与最小二乘。几何外边界及紧邻内层固定为零位移；marker 孔洞按物理邻距建立连续性；内部缺失区输出 `inferred_mask`。

- `screened_poisson_lambda_per_mm2`：弱筛选泊松阻尼。
- `trusted_no_contact_mask`：显式可信无接触点软零位移锚定。
- `linear_solver`：`lsmr` 或 `spectral_pcg`。
- `lsmr_backend`：`jax` 或 `cuda`；CUDA 要求 float32 和已构建扩展。
- 浮点容差：`min(atol,btol) >= 1e-6` 时迭代 float32，否则 float64。

置信度只作诊断，不参与求解或预览。

## 6. 模型训练

`optical-train` 从 `optical_anno` 的标注批次读取几何、RGB、接触核心和曲率，先拟合 `BackgroundMLP`，再用预测背景的残差训练 `MLP8`。

训练数据分段：

- 空悬帧和超深压入帧只参与背景。
- 接触帧同时参与背景和 LUT。
- 压穿帧排除。
- 背景接触排除带由 `normal_calibration.background_contact_exclusion_margin_px` 控制。

`calibrate-norm` 的图片配对训练已删除。`calibrate/utils/norm_pipeline.py` 只保留 `optical-train`/`optical_anno` 共用的帧准备、样本缓存和数据集接口。

## 7. 输出与缓存

| 文件 | 含义 |
|---|---|
| `reference_coordinates.npz` | 冻结弧长坐标图 v2 |
| `lut_material_grid.npz` | 冻结逆采样网格与坐标/相机/模板声明 |
| `normal_lut.npz` | MLP8 权重、归一化、RGB 范围、metadata |
| `background/background_mlp.npz` | BackgroundMLP 权重、曲率归一化、平滑半宽 |
| `training.json` | 配对训练与验证报告 |
| `<图片名>_local_result.npz` | 位移、XYZ、坡度、曲率、掩码、求解信息 |

结果 NPZ 的 `rgb_residual_alignment` 为 `none`，`domain_kind` 为 `black_frame_tangent_v1`。当前路径不再写 table 专用 `confidence` 字段。

## 8. 模块职责

| 位置 | 职责 |
|---|---|
| `reconstruction/surface_reconstruction/` | marker 检测、跟踪、双三次曲面 |
| `reconstruction/pipeline.py` | 单图输入解析、参考几何、局部求解编排 |
| `reconstruction/accelerated.py` | GPU 会话、逐帧采样/背景/求解 |
| `reconstruction/local_recon.py` | 离线局部方程、输入校验、结果保存 |
| `optical_learning/background.py` | BackgroundMLP |
| `optical_learning/model.py` | BackgroundMLP + MLP8 配对 |
| `optical_learning/paired_training.py` | 配对训练与验证 |
| `utils/normal_mlp.py` | MLP8 特征、加载、CPU 推理 |
| `utils/jax_local_reconstruction.py` | 局部几何、线性算子、LSMR/PCG |
| `utils/jax_optical_reconstruction.py` | 曲率平滑、背景残差、MLP8、离线适配 |
| `utils/calibration_store.py` | mlp8 注册表与模型/网格解析 |
| `experiments/` | 球冠、深度、轨迹和背景验证 |
| `tests/` | 本地回归测试 |

依赖方向：入口 → `reconstruction/`、`optical_learning/`、`calibrate/` → `utils/`。`utils/` 不反向导入上层流程。

## 9. 开发验收

```bash
uv run recon --image assets/pics/cap.npz --fast-output --output /tmp/recon.npz
uv run optical-train --help
uv run python -m pytest -q tests
```

关键检查：

- 模型 `method=mlp8` 且带 `background_model`。
- 参考图、材料网格、模型和 `contact_offset_mm` 一致。
- NPZ 含 `st`、`color_residual_grid`、`photometric_valid_mask`。
- 旧 table/mlp3/mlp5/mlp6 模型、旧 `calibrate-norm` 报告和 CPU SciPy 结果不能混用。
- `physical_model/`、`sim2real_trial/` 是本地废弃目录，不进入包、CLI 和当前验收。
