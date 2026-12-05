# 代码审阅报告（2026-12-03）

## 范围与方法

| 项 | 内容 |
|---|---|
| 范围 | 全仓库当前可运行代码：已跟踪 108 个 Python 文件，加上未跟踪的 78 个（约 3.9 万行） |
| 分工 | 三个 subagent 分模块静态审阅：标定与重建主链路 / 公共工具与实验脚本 / 光学新代码 |
| 补充检查 | 全量 `compileall` 通过；29 个关键模块导入通过；docs 相对链接、pyproject 包与入口、配置键一致性由主 agent 核对 |
| 未覆盖 | GPU 求解路径未运行（本机当前无 CUDA 设备）；测试套件未执行（pytest 未安装）；`calibrate/` 下少数工具脚本只做索引级浏览 |

严重度：P0 = 会在正常使用中静默产出错误结果；P1 = 特定输入出错、语义分叉或让审阅结论失真；P2 = 常数来源、重复实现、可维护性。

## 必修（P0）

**1. 单目标定接受 3 个视图并直接覆盖相机产物** — `calibrate/utils/camera_calibration.py:39,250-253`（已核对）
`MIN_CALIBRATION_VIEWS = 3`，提前结束采图后 `split_calibration_validation_indices` 会分成 3 张标定 + 1 张验证，`cv2.calibrateCamera` 在 3 视图下仍返回结果，随后无条件写出 `camera_params.npz`。三视图约束不住 4 内参 + 5 畸变参数，错误内参直接进入整体重建和局部重建。
建议：最少视图提到 8–10 张，或在保存前加参数稳定性与 RMS 硬门槛，不足时直接报错。

**2. 双目产物的右目校正内参取自左目 P1** — `calibrate/utils/stereo_calibration.py:288-290`
`rectified.right = dict(rect_cam)`，而 `rect_cam` 的 fx/fy/cx/cy 全部来自 `P1`；同文件 `:105` 的右目校正实际使用 `P2`。用保存的内参反投影右目校正像素时，cx 偏差直接转成射线角度偏差。
建议：左右分别从 P1 / P2 取内参，`T_mm` 保持真实基线。

**3. 整图留出验证在少评帧时仍报全部通过** — `optical_learning/validation.py:111`（已核对）
`all_held_out_points_evaluated=True` 是硬编码；`optical_learning/paired_training.py:264-266` 遇到核心区无样本的留出帧会 `continue`，`images` 只包含有样本的帧，`passed` 可能建立在少评帧上，报告却声明全部留出点已评估。
建议：缺失核心样本记为 failed 并让整批不通过，或删掉这个字段改由 `images` 长度推导。

**4. 一张时间戳无法解析的图会让独立背景复核整体退化为单组** — `optical_anno/review.py:199`（已核对）
`index_groups = [range(len(entries))] if unknown else [...]`：`unknown` 非空时整批变成一个 donor 组，`capture_sessions` 得到的时段与光照预设分组全部丢弃，跨预设帧被混进同一个背景模型。
建议：只把 `unknown` 中的帧回退为独立分组，已知时段的帧继续按 session / preset 分组。

## 应修（P1）

### 标定

- `calibrate/utils/stereo_calibration.py:175-200,257-261`：`left/right_reprojection_rms_px` 与逐视图误差来自最后一次单目 `calibrateCamera`，保存的 K/dist 却是 `stereoCalibrate` 修正后的，质量指标描述的不是落盘模型。建议用最终 K/dist 重算，或字段名标注 `pre_stereo`。
- `calibrate/utils/stereo_calibration.py:594-595,779-780`：`stereo_rms_px`、极线 `dv`、三角化间距只被打印，保存前没有通过/拒绝门槛，一组误检图会静默成为最终标定文件。
- `calibrate/utils/coded_circle_board.py:284-298`：`aspect_y` 只尝试 (1.0, 1.75, 0.55) 三档，再用 2.6/2.8/3.0 倍容差搜索，透视连续变化时落在这三档之外就漏检；后续单应性只做验证，补不回漏检点。建议由四点解析单应性直接算行列步长。

### 重建

- `reconstruction/surface_reconstruction/surface.py:148,162-166`（已核对）：`z = max(Q[:,2], 0.1)` 后 Jacobian 仍按 `-Q[:,0]/z²` 对 Q2 求导；钳制分支上 `dz/dQ2 = 0`，残差与 Jacobian 不一致，GN 步可能不是下降方向。
- `reconstruction/surface_reconstruction/_surface_fit.py:32-114`：用 114 行重写 SciPy `least_squares(trf, soft_l1)` 内循环，只在 prior 非空时启用，异常情况静默返回 None 回退；快慢路径没有数值等价测试，SciPy 版本变化会悄悄改变重建行为。

### 跟踪与匹配

- `reconstruction/accelerated.py:303-311`：有 Background 模型时走 `_fit_paired_frame`/`_match_current_markers`，没有时只对参考 tracker 做一次 LK；独立帧在无 Background 模型时可能整帧 `valid=False`，几何上本可恢复。
- `reconstruction/surface_reconstruction/tracking.py:304-310`：用参考/当前黑框 bbox 的轴对齐缩放 `(w-1)/(rw-1)` 对齐 marker 像素，变换里没有旋转与透视项，旋转或强透视时 anchor 误差超过 `0.5·pitch` 门限会漏配或错配 ID。

### 光学链路

- `optical_learning/train.py:65,90`（已核对）：只记录 `regions_sha256=labels_digest`，从不与标注目录 `report.json` 里的 `regions_sha256` 比对；发布后标签被改仍能训练，`trainable` / `region_counts` 变成过期信息。
- `optical_learning/paired_training.py:428`：全量最终模型在 `use_internal_validation=True` 时仍 `select_epoch=True`，`train_normal_mlp.py:241-258` 从含留出帧的 `image_ids` 里划 development 选 epoch，超参受验证帧影响。
- `optical_anno/pipeline.py:111`：`abs(old.indentation_depth_mm - auto.indentation_depth_mm)` 对 `status='skip'` 且深度为 None 的历史标注（旧 circle/ellipse 形状）直接 TypeError。
- `optical_anno/brightness.py:60`：所有帧固定用 `background_contact_exclusion_margin_px`，忽略 `deep_contact_depth_mm` / `deep_background_contact_exclusion_margin_px`，深压帧 40 px 内的弹性漏斗会当成亮度变化。
- `optical_anno/background.py:238`：donor 接触排除半径默认 15 px，两个调用方都没传参，也没用配置的 40/60。
- `optical_anno/review_evidence.py:188` 对照 `optical_anno/pipeline.py:366`：审核卡的 `core_sample_count` 只统计光度与 u≤α，发布校验的 `core_points` 还要求 `sample_valid` 与斜率有限，同一帧可同时出现「30+ 点」与「<30 不通过」。
- `optical_anno_precise/audit.py:58`：光场审核对所有帧两两组合，每对都在整张材料网格上重算 mask/median/bincount，帧数到数百后 prepare 是 O(N²)。
- `optical_anno_precise/pipeline.py:145`：逐帧 `LightSample` 与 contact mask 全部留在内存，循环结束才落盘，长录像线性涨到 OOM。
- `optical_anno/parallel.py:25`：`workers>1` 时 spawn 把 `MaterialBackground`（堆叠全部 donor 帧的图与法向）pickle 给每个 worker，4 worker 就是数 GB 重复反序列化。
- `optical_anno_precise/pipeline.py:139`：只凭 `light_audit.json` 存在就跳过几何/预览/`contact_masks` 生成，中断或几何更新后会沿用旧审核。
- `utils/jax_optical_reconstruction.py:163-171` 对照 `reconstruction/local_recon.py:519-527`：CPU 把 `equation_valid` 外的 confidence 收口为 0，JAX 只在零斜率与 trusted 两处置值。当前两边输出等价：table 的 `supported_mask` 恒等于 valid（`utils/normal_models.py:44-46`），`lookup_slopes_jax` 末尾已把 valid 外的 confidence 归零（`:308-310`），MLP 的 confidence 为 None。等价依赖两个隐式不变量，table 的 supported 一旦收窄到标定色域，GPU 会继续用外推坡度而 CPU 把该点踢出方程。

### 实验脚本

- `experiments/rgb2normal/evaluate.py:23`：`capture_sessions` 对整个列表一次性 `strptime`，`frame_000001.npz`、`capture_<ts>_01.npz` 都会解析失败并整体退化为单 session，`SESSION_GAP_SECONDS` 失效，跨光照帧被池化成同一个背景中位数。
- `experiments/trajectory/diagnostics.py:111`、`experiments/normal_validation/run.py:387`、`experiments/trajectory/contact_recovery.py:179`：用 `cv2.imread` 读会话图像，线性 `.npz` 返回 None 后崩溃；主链路入口是 `utils/image_io.load_linear_image`。
- `experiments/lut_quality/metric.py:387`：`split='auto'` 只在 `validation_status=='training_only'` 时切 holdout，其余情况直接拿全样本当参考集，报告只记 `split='all'`，不提示参考集可能包含 LUT 的训练位姿。
- `experiments/trajectory/thickness_sweep.py:80,136,146`：用各自 mask 上的 `position_rmse_mm` 选 best thickness，各厚度的帧集不同且与配准目标同函数，排序不可比；同处已算出 `common_position_rmse_mm`。
- `experiments/normal_validation/run.py:438-442`（已核对逻辑）：空或单帧时 `rms_deg`、`per_frame_rms_std_deg` 为 None，`f'...{x:.2f}'` 与 `min(ys)` 抛 TypeError / ValueError。
- `experiments/background_validation/run.py:640-641`：`inside_markers` / `extrapolated_border` 无样本时 `rgb_rmse=None`，`:.6f` 格式化崩溃。

## 整理（P2）

**常数来源。** `surface.py` 的 `pixel_sigma=0.5`、`metric_sigma=0.015`、`temporal_sigma_mm=3`、hinge 权重 10、trim 2.5/3.0/0.2；`markers.py:149-155` 的 `0.5*median` 尺寸过滤与 `:666-679` 的默认 8 px；`utils/camera.py:102` 的白平衡容差 `max(250., .1*T)`（6500 K 下允许 ±650 K）；`utils/surface_projection.py:169` 的 1 px 收敛门槛；`optical_anno/pipeline.py:127` 的核心点数 30、`peak_u∈[0.70,1.25]`；`experiments/rgb2normal/evaluate.py:13` 的 60 s / 4 帧 / 15°；`experiments/indentation_analysis/curvature_depth_sweep.py:44` 的 `exp(-2(d/r)²)` 与邻域参数。这些数直接决定筛选与拟合行为，当前缺标定值、消融或公式来源。

**重复实现。** `_sha256` 出现在 5 个模块，`_write_csv` 4 个，`_write_json` / `_json_value` 各 3 个且落盘策略已分叉（有的原子写、有的直接写）；`experiments/background_validation/run.py:135` 与 `experiments/normal_validation/run.py:115-195` 的帧准备几乎逐行重复，后者被前者以私有名导入；`experiments/lut_quality/runner.py:440` 与 `metric.py:452` 是同一加权规则的两份；`reconstruction/surface_reconstruction/markers.py:452-494` 的 `_matching_frame_mask_full` 与 `_matching_frame_mask` 是同一套轮廓匹配的两份；`experiments/background_validation/run.py:199`、`normal_validation/run.py:166`、`utils/jax_surface_reconstruction.py:190` 三处内联同一套光度有效判据。

**跨模块私有依赖。** `optical_learning/calibration.py:10`、`optical_anno/review.py:13`、`fit.py:11`、`geometry.py:15-20`、`presence.py:15` 从 `calibrate.utils.norm_pipeline` 导入 `_coordinate_metadata`、`_save_npz`、`_MIN_PEERS` 等私有符号，改签名会直接打断光学流程。

**写入与断言。** `optical_learning/background.py:67` 的 `BackgroundMLP.save` 与 `paired_training.py:469-471` 的 `training.json` 直接写最终路径，中断会留下半成品；`optical_optimize/slope_optimize.py:168` 用 `assert` 校验等预算，`python -O` 下失效；`calibrate/utils/stereo_calibration.py:582` 用 `assert image_size is not None` 做输入校验。

**失效配置。** `local_reconstruction.spectral_poisson_initialization_iterations`、`realtime_solver_max_iterations`、`realtime_solver_tolerance` 在仓库内无消费者；`calibrate/utils/coded_circle_board.py:22-25` 的 `large_diameter_ratio` 从未被读取；`calibrate_stereo.py:56-67` 暴露的 `--cols/--rows` 只要不是 7×5 就抛未捕获 ValueError。`norm_pipeline.parse_settings` 与 `local_recon.load_local_reconstruction_settings` 都不拒绝未知键，拼错的字段静默失效。

**数值与边界。** `optical_learning/model.py:34` 用 `!=` 比较浮点 `curvature_smoothing_half_width`；`optical_anno/preview.py:88` 对空 `images` 取 `tiles[0]`；`reconstruction/relief.py:28-36` 的 `spsolve` 结果不查有限性与奇异性；`experiments/rgb2normal/metric.py:39` 用精确浮点相等处理 tilt 上边界。

**风格。** `reconstruction/local_recon.py:70-118` 的逗号后无空格、`=` 两侧缺空格与全仓库风格不一致。

## 仓库状态与文档一致性

1. **测试全部在 Git 之外。** `.gitignore` 整目录忽略 `tests/`，34 个测试文件都不入库；`docs/structure.md:532` 声称“`tests/test_norm_calibration_pipeline.py` 单独解除测试目录忽略”，与 `.gitignore` 不符。
2. **验收命令失真。** `docs/structure.md:526-528` 的两条 `unittest discover` 命令：`tests/test_color_difference.py` 不存在（实测 0 tests、返回成功，属于假通过）；34 个测试里 24 个 `import pytest`，而 `pyproject.toml` 没有 pytest 依赖，按文档跑会 ImportError。
3. **新增代码未入库。** 78 个 Python 文件（约 1.6 万行）处于未跟踪状态，包括 `optical_optimize/`、`experiments/` 的大部分新实验和 JAX 工具。
4. **复现章节指向已删代码。** `docs/新方法说明.md:165-190` 的 8 个路径不存在：`optical_anno/generation_03/run.py`、`optical_learning/generation_02/model.py`、`tools/` 下 6 个脚本。
5. **18 处文档链接指向不存在的文件。** `docs/LUT质量评估方法与复现交接.md` 有 9 处引用 `../experiment/...`、`../utils/lut_results.py`、`../configs/...`（目录实际为 `experiments/`）；`docs/structure.md:205` 指向缺失的 `color_balance.md`；`docs/optical_model_review.md` 缺 2 个引用文档；`docs/mlp_lut_research.md` 有 5 处指向 `lut/` 下的本地产物。
6. **打包声明不全。** `pyproject.toml` 未声明 `experiments.zed_marker_eval`、`experiments.normal_validation`、`experiments.background_validation`；`optical_optimize/` 未声明且无 `__init__.py`（`optical_learning/`、`optical_anno/` 同样无 `__init__.py`）。
7. **两个接触面偏移并存。** `config.yaml` 里 `contact_surface.offset_mm: 8.2` 与 `reconstruction.contact_offset_mm: 7.0` 同时存在，`reconstruction/pipeline.py:307-310` 让后者优先；`docs/structure.md:32` 又写“当前配置为 7”，与 8.2 冲突。改任一处都要同步核对 LUT 元数据与材料网格，否则触发 `local_recon.py:877` 的拒绝。
8. **背景光场描述过期。** `docs/structure.md:518` 写“仓库不包含背景光场生成算法”，而 `optical_learning/background.py` 正是背景 RGB 预测模型。
9. **版本号分叉。** `optical_anno/annotation.py:206` 写 `generation='generation_03'`，`optical_learning/paired_training.py:40` 是 `generation_04`，`generation_03` 代码已从磁盘删除。

## 验证情况

- `python -m compileall` 覆盖全部项目源码，无语法错误。
- 29 个关键模块（recon、pipeline、local_recon、标定 CLI、JAX 工具、光学管线、实验 runner、capture）在 CPU 上导入成功。
- 单测未执行：pytest 不在依赖中，且部分用例需要数据或 GPU；本机 `jax.devices()` 当前为 CPU。
- 报告中标「已核对」的条目均由主 agent 直接读源码确认；其余来自分模块审阅，按文件行号可复查。
