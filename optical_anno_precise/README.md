# 手眼真值光场标定

该流程使用标定录像训练 Background 和 MLP8 LUT，再用独立验证录像评估背景颜色、法向和球冠重建。输入为每段录像的 `camera.avi`、`frames.csv`、`points.csv`，以及仓库已有的相机参数、手眼变换和参考图。标定球半径为 **3 mm**，直径为 **6 mm**。

1. 以 `frame_id` 对应 AVI 的解码顺序。用两份 CSV 的 `elapsed_s` 线性插值得到相机采集时刻的测量坐标，再应用 `T_measurement_to_camera`。超出测量时间覆盖的边界帧保留最近端点和来源标记，参与光场审核。
2. 每帧从 marker 拟合整体曲面，使用参考图冻结的同一材料坐标图。以整体曲面与测量球的三维交线界定接触区，取相机射线与对应球冠的交点计算真值法向。训练按压入深度分段路由：通过光场复核的空悬帧（`depth ≤ 0`，全有效胶面）与超深压入帧（`4.5 < depth < 6.0 mm`，保护圈 60 px）仅参与背景光场拟合，`0 < depth ≤ 4.5 mm` 接触帧同时参与背景与 LUT 训练（`depth > 3.0 mm` 使用 60 px 保护圈，其余 40 px），球体整体越过基准曲面的 `beyond_surface` 帧（`depth ≥ 6.0 mm`）同时排除。独立验证录像评估全部通过复核的接触帧。
3. 按[光场审核提示词](光场审核提示词.md)复核匹配的非接触材料点，并用原图和未压入对照检查局部压痕。光场异常帧和缺少可见压痕的帧从训练及球冠评估清单中剔除。
4. 用标定录像的全部入选帧各训练一次 Background 和 MLP8 LUT。背景取有效线性 RGB（空悬帧取全有效胶面，浅中压取球投影外扩 40 px，深压取外扩 60 px），用 ReLU 32×2 网络预测。LUT 使用实测减背景的有符号 RGB、材料坐标和局部曲率，按 `normal_calibration.contact_core_radius_fraction`（Hertz 刚性贴紧核心区 `u ≤ α`，8.2 mm 配置为 `0.65`）与 `depth ≤ 4.5 mm` 接触样本及背景零斜率采样训练 MLP8 32×3。LUT 轮数取 `normal_calibration.mlp.epochs`，当前配置为 200 轮。
5. 在独立验证录像上，背景 RGB RMSE 按球投影外扩保护圈外有效点计算，法向角 RMS 和固定真值球心的径向 RMSE 按刚性贴合核心区 `u ≤ α`（读取 `normal_calibration.contact_core_radius_fraction`，当前为 `0.65`）计算。自由球冠主评价从点云检测压入区，借助相邻帧选点，固定实物半径并逐帧拟合球心。用该球心与 marker 基准曲面求几何接触半径，取半径的 α 倍划定预测核心。形状 RMSE 使用预测核心内全部几何和光度有效的重建点，评分时固定拟合球心。位置评价和延迟扫描使用该球心与时间配对的手眼测量。

球心定位及位移的真值取自原始 WinRDS 测点。对记录时间为 `t` 秒的图像，按 `t + video_evaluation.measurement_time_offset_ms / 1000` 线性插值。默认 −20 ms，填 0 可用原始记录时刻。标定、训练和逐像素背景与法向评价继续使用原先冻结的审核样本及几何标签。

每次视频评价同时生成延迟扫描。配置区间中各档使用共同可配对的拟合帧，比较三维球心位置 RMSE 和连续采集帧的位移向量误差。正式报告使用配置的偏移，对该偏移能被两个测点夹住的全部拟合帧评分。测量时间范围外的球心仍保存在逐帧结果中。

## 运行

```bash
uv run python -m optical_anno_precise prepare
# 保存标定录像的 light_decisions.json 和 contact_decisions.json
uv run python -m optical_anno_precise train
# 保存独立验证录像的 light_decisions.json 和 contact_decisions.json
uv run python -m optical_anno_precise evaluate
```

工作目录默认为 `assets/optical_anno_precise`。可通过 `--work-dir` 指定新批次，或用 `--workers` 并行准备几何。仅导出对齐结果时使用 `align`。评估中断后可用 `evaluate --resume` 继续。调整时间参数后也可续跑并复用已有点云。旧批次若需要保留原始配置文件，可用 `evaluate --config 原配置.yaml --timing-config 评价配置.yaml --resume` 单独指定时间设置。默认参考图为 `assets/reference_flat.npz`。

验证录像目录可用 `validation_exclusions.json` 记录事后排除的采集帧。`frames` 数组每项包含原始录像帧号 `capture_frame_id`、对应图像名 `image_key` 和排除原因 `reason`。评估将这些帧标记为 `validation_excluded`，并在 `selection.csv` 中保留原因。

| 产物 | 内容 |
|---|---|
| 各录像的 `alignment.csv`、`images/` | 无损导出的解码帧、测量点来源和相机系球心 |
| 各录像的 `geometry.csv`、`contact_masks.npz`、`previews/` | 几何状态、观测材料网格上的接触掩码及原图轮廓 |
| 各录像的 `light_audit.json`、`light_decisions.json` | 光场审核证据和复核结论 |
| 各录像的 `contact_audit.json`、`contact_previews/`、`contact_decisions.json`、`selection.csv` | 压痕证据、复核结论和实际入选状态 |
| `models/lut/`、`models/background/` | 配对模型、冻结材料图和全量训练记录 `models/lut/training.json` |
| `evaluation/summary.json`、`evaluation/per_frame.csv` | 独立验证汇总和逐帧误差 |

逐帧 JSON 的 `sphere_fit` 保存点云定位结果，`fit_points_rmse_mm` 为拟合点残差，`radial_rmse_mm` 为整个预测核心的形状误差，`reference_core_rmse_mm` 为同一球在标注核心上的误差。`reference_core_fit` 单列使用标注辅助的拟合。对应的 `caps/*.npz` 中，`candidate_selected` 标记定位使用的点，`predicted_core_rc` 和 `radial_rc` 分别标记预测与标注核心的评分点。轨迹录像使用盲追踪球心进行时间评估。下列命令从原始 J 形录像开始，逐帧重建后进行单位尺度刚体配准。可用 `--reconstruction-dir` 指定已有逐帧重建 NPZ 目录，复用实测点云。

```bash
uv run python -m experiments.trajectory assets/traj_videos/J-r \
  --calibration assets/optical_anno_precise_offset_8p33_core065_merged_20261203/models_all/lut/normal_lut.npz \
  --reference-image assets/reference_flat.npz
```

两种视频入口都在输出目录写入 `video_timing.json`（配置偏移、同帧零偏移对照及扫描最优值）、`time_offset_scan.csv`（每档偏移的误差和覆盖）和 `video_steps.csv`（逐对三维位移向量误差及超限标记）。三维位移误差的单位为 mm。
