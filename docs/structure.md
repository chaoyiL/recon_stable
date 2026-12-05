# 当前仓库结构与主链路

核对日期：2026-11-07。压球图片标定的算法和文件契约见 [cali_norm_plan.md](cali_norm_plan.md)，五种法向模型与历史效果见 [mlp_lut_research.md](mlp_lut_research.md)。

2026-11-06 更新：`physical_model/` 与 `sim2real_trial/` 两条光场路线已暂时废弃。代码、配置和历史产物仅在本地保留，整目录加入 Git 忽略并移出跟踪，相关包、CLI 和专用 GPU 可选依赖不再注册。它们不属于下述当前标定与重建主链路。

## 1. 主链路与坐标约定

```text
底色图 → 黑框内部轮廓/marker → 参考 marker 曲面 → 法向等距偏移 → 冻结接触面参考弧长图
                                               ↓
压球图 → 从参考图恢复 ID → 全量有效 PVC marker 整体拟合及曲率 → 位置/深度标注 → 最终接触几何
                                               ↓
                              marker 曲面法向等距偏移 → 当前接触面
                                               ↓
规则 st → 同一个参考弧长图反解 → 原生 a,b → 当前/参考 XYZ 和各自 UV
                                               ↓
入口读取线性 RGB → 两张图分别采样 → 有符号曲面域色差
位置/深度 + 最终整体曲面 + 真实球半径/侧 → 球心及接触交线 → 同 UV 射线的固定球冠 → 法向/坡度
                                               ↓
统一有效索引配对 → 整张图片留出验证 → 通过后发布最终 LUT
```

- `parameters / coordinates / material_coordinates`：模板定义的原生材料参数 a,b，单位 mm；双三次曲面始终表示 `Q(a,b)`。
- `st`：参考曲面两族三维材料曲线的归一化累计弧长，无量纲。它通常相互耦合，不能代替物理距离或直接传入 bicubic basis。
- `uv`：含相机畸变的原图像素坐标。当前图与参考图使用各自的 UV。
- 三套网格 `geometry / lightfield / observation` 使用同一张参考弧长图，只改变输出分辨率。`lightfield` 仅为保留的接口名称，不生成背景光场。
- 局部基统一为最终规则 st 网格的列、行方向：`frame_convention=st_grid_columns_rows`。

弧长图从 129² 原生网格开始积分，加密至 257²、513²、1025²；收敛和每个 cell 的正 Jacobian 均通过才接受。正向插值和二维 Newton 逆解共用同一表达式。坐标图 UUID 随文件保存/加载保持不变，当前形变不会重新定义材料身份。

图片法向标定和完整重建使用 `contact_surface.offset_mm` 指定的接触面。对 marker 曲面 `Q(a,b)`，单位法向 `n = (Q_a × Q_b)/|Q_a × Q_b|`，接触面为 `Q_contact = Q + d n`，其中 `d` 单位 mm，当前配置为 7。正方向与材料网格列×行法向一致；负数反向，零表示不偏移。参考弧长、XYZ、UV、球边界反投影及局部重建均由接触面计算。独立整体重建和 `get-surface` 仍输出 marker 下曲面。

重建轮廓以黑框内沿为准。参考黑框反投影到偏移后的接触层，得到冻结原生参数范围；原 marker 域外沿边界切向延拓，再施加厚度偏移。
当前图、参考图和球面标签共用此域，各帧按自身黑框 mask 裁剪。延拓的 marker 面位置和一阶导连续；偏移面的参数速度可在原域边缘跳变，
弧长积分在这些边界分段使用两点 Gauss 求积，保持三维曲线长度定义和原收敛精度。

几何缓存、样本、LUT 和冻结材料网格记录 `contact_offset_mm` 与 `domain_kind=black_frame_tangent_v1`。
调整厚度或域模型后须从 `prepare` 开始重算；旧产物不可混用。当前黑框域产物在 `assets/normal_calibration/black_frame/`，
旧产物、原始图片及人工标注保留。marker 域外的几何是外推，局部结果以 `extrapolated_mask` 标识，不代表已有外侧光度标定。

## 2. 黑框区域与整体重建

`get-surface` 和图片标定均直接使用 `markers.find_inner_region` 返回的 `InnerRegion(roi, contour, mask, marker_mask)`，不初始化独立分割后端。mask 填充实际内部轮廓，包含黑色 marker；marker 搜索使用根据黑框距离与实际十字尺寸得到的独立 `marker_mask`，排除边框反光并保留阴影内凹处的标记。搜索不再使用固定图像横坐标，输出的中心和连通域仍使用原图坐标。旧 `find_inner_roi` 仍返回搜索矩形。

候选轮廓可能因深色胶皮与黑框连通而内陷。检测器从候选边缘估计黑框与胶皮的灰度，在更低阈值下寻找位置及覆盖相符的闭合内框，再向内收一像素以排除轮廓中的黑框像素；保留实际凹形边界，不用矩形或凸包补齐。

`SurfaceReconstructionSession.process(frame, fit=False)` 只推进跟踪，仅输出跟踪观测。`fit_observations` 读取已有观测并用全量有效 PVC marker 拟合（偶发误检由 `SurfaceModel` 自带异常点剔除处理），保留跟踪位置供光度屏蔽。每张独立照片重新从同一底色图初始化；重复调整标注复用同一缓存。

`SurfaceReconstructionProvider` 提供：

| 方法 | 用途 |
|---|---|
| `reconstruct` | 普通整体重建，默认使用当帧黑框 mask |
| `track_frame` | 缓存观测，仅执行跟踪 |
| `fit_tracked_frame` | 使用全量有效缓存观测拟合并生成三套网格 |
| `sample_coefficients` | 评估已有系数，供参考预览和缓存回放 |
| `bind_coordinate_chart` | 绑定已建立的参考弧长图 |
| `reset(clear_coordinate_chart=False)` | 重置跟踪，默认保留材料坐标身份 |

参考初始化要求完整 48 点网格。最终整体拟合沿用 provider 的覆盖、重投影和度量门槛；ambiguous 不接受。

```bash
uv run get-surface --image input.png --output overall_surface.npz
uv run get-surface --image input.png --output overall_surface.npz \
  --coordinate-reference assets/normal_calibration/black_frame/reference_coordinates.npz
```

未指定参考图时，首个有效曲面建立坐标图，另存为 `<output_stem>_coordinates.npz`。完整局部重建使用标定时建立的接触面坐标图；独立 `get-surface` 输出仍是 marker 曲面。

## 3. 图片标定命令

保留 `calibrate-norm` 命令。当前配置为 `input_mode: images`，外部两数组输入继续可用；图片工作流需要在 `config.yaml` 填写本次数据：

```yaml
normal_calibration:
  method: table                 # table / mlp3 / mlp5 / mlp6 / mlp8，训练和读取共用
  lut_dir: lut
  input_mode: images
  images: ["assets/cali_norm_pics/*.npz"]
  reference_image: assets/reference.npz
  sphere_radius_mm: 10.0          # 示例；必须换成本次真实半径
  sphere_side: positive_normal    # 或 negative_normal，须明确球心相对局部基准法向的侧
  boundary_model: zero_boundary_displacement
  work_dir: assets/normal_calibration
  annotations_file: assets/normal_calibration/manual_regions.yaml
  input_file: assets/normal_calibration/normal_samples.npz
```

`zero_boundary_displacement` 假定标注的接触边界三维点同时位于最终整体曲面与球面；可见球轮廓或普通 ROI 不具备这个语义。图片路径、底色、真实半径和球心侧不会从旧标注推断。路径相对配置文件解析。

```bash
uv run calibrate-norm --config config.yaml --stage prepare
uv run calibrate-norm --config config.yaml --stage annotate
uv run calibrate-norm --config config.yaml --stage samples
uv run calibrate-norm --config config.yaml --stage fit
# 图片模式省略 stage 时顺序执行 all。
```

| 阶段 | 行为 |
|---|---|
| `prepare` | 检测参考/当前黑框、参考完整 ID 初始化、独立跟踪、保存可回放缓存；不要求球半径 |
| `annotate` | 对缺标注图片打开三面板编辑器；accepted/skip 默认复用，`--edit` 重新编辑 |
| `samples` | 无界面读取缓存与 accepted 标注，重新拟合最终曲面，生成颜色/球面标签和逐图报告 |
| `fit` | 读取聚合样本及同批 reference 几何缓存；训练、整图留出验证，发布最终 LUT 和重新生成的采样网格；不读取原图、不创建 GUI |
| `compare` | 同一外层图片分组拟合 table、mlp3、mlp5、mlp6、mlp8，分别保留候选、报告和效果图；失败不更新当前模型 |

CLI 还可使用 `--images`、`--reference-image`、`--sphere-radius-mm`、`--sphere-side`、`--annotations` 和 `--output` 覆盖配置。`--input` 选择外部样本模式，与 `--images` 互斥；默认阶段为 fit。

```bash
uv run calibrate-norm --input external_samples.npz --output external_lut.npz
```

外部样本须包含 `color_residual_samples(N×3)`、`slope_samples(N×2)` 和与配置一致的 `contact_offset_mm`；输出标记为 `unvalidated_external_samples`。缺少接触面或坐标声明的旧 LUT 不能直接用于 `reference_arclength` 输入。

图片标定在有效材料网格上直接计算观测减参考的原始有符号线性 RGB 色差，从接触区提取训练样本，同时用于背景质量验收。帧缓存、样本与 LUT 统一记录 `rgb_residual_alignment=none`；已有几何可直接重跑 `samples` 和 `fit`。外部扁平样本同样按原始色差拟合。

### 标注操作

三个面板显示原图与 marker 屏蔽、投影回原图的曲面色差、整体曲面主曲率或球面法向。初始预览与按 `g` 最终确认共用当前压球图的全量有效 PVC marker 整体重建 UV。右图初始显示 `max(|k1|,|k2|)`（mm⁻¹），球面标签通过后显示 RGB 编码的相机 XYZ 法向。

在中间色差图拖动绿色轮廓，移动压入轴与整体曲面的交点；滚轮每格改变 `0.01R` mm 的压入量。每次编辑实时计算球与重建曲面的交线并含畸变投影，轮廓可非圆。球心为 `C=A+sigma*(R-d)*n0`，其中 A 是选点的曲面逆投影、n0 为曲面单位法向、sigma 为配置侧别。最大压入量是球半径 R，允许 `d=R`；编辑下限 `1e-4R` 避免零面积接触。面板显示当前/最大压入量，橙线显示能完整投影时的最大深度轮廓。模型沿用零边界位移假设，平面情形退化为半径 `sqrt(2Rd-d²)` 的空间圆。

| 操作 | 行为 |
|---|---|
| 拖动绿色轮廓内部或边缘 | 移动接触位置并实时更新形状 |
| 中间面板滚轮 | 调整法向压入量，裁到允许范围 |
| `c` 后点击 | 设置接触锚点 |
| `z` | 撤回；完整拖动算一步 |
| `g` | 一次触发最终曲面拟合、背景检查和球面法向预览 |
| `Enter` | 一次触发重算，通过后保存并继续 |
| `x` | 跳过 |
| `q`、`Q`、`Esc` 或关闭 | 保存草稿并退出 |

保留原三栏大小、字号与等比例显示；鼠标按面板偏移和缩放转换到原图像素。只写标注 YAML，不自动保存检查图片。形状由球—曲面相交决定，不提供手调半径或顶点。无效编辑回退并显示原因，过期结果不能接受。

标注 YAML v2 新增 `shape=sphere_contact`、`indentation_depth_mm`，`center_px` 为整体曲面上的压入锚点投影，`contour_px` 为计算轮廓。旧圆/椭圆/多边形仍能读，打开时保留中心并估计初始深度，须在新流程重新确认。新格式 accepted 默认复用，`--edit` 可重开。图片 key 为相对 `image_root` 的完整路径。

最终重算保持原图锚点和深度不变，直接基于全量有效 PVC marker 整体曲面（硬 PVC 底层只随整体等距弯曲）求取球—曲面交线、球心、轮廓与法向标签，使颜色与标签来自同一最终曲面。`REJECTED` 诊断预览仅用于检查，训练样本只从通过验收的记录导出。修改标注后从 samples、fit 重跑；相机、模板或参考坐标图变化后重跑 prepare。

回调将最终轮廓同步给编辑器，再确认其与最终曲面一致；最终拟合正常引起的轮廓变化不会要求第二次按键。中心、深度等输入变化，或刷新后仍不一致时，结果仍视为过期。

## 4. 颜色、球面标签与 LUT 验证

### 相机颜色契约（2026-11-02 核对）

本机 LRCP V1080P（USB `05a3:9230`，`/dev/video2`）通过 V4L2 查询得到当前
`YUYV 640×480 @ 30 FPS`，`colorspace=8`、`xfer_func=1`、`ycbcr_enc=1`、
`quantization=0`。传递曲线的显式声明是 **BT.709**；YUV 编码矩阵是 **BT.601**，
默认量程按 limited range 解释。sRGB 与 BT.709 的原色色度相同，但逆传递曲线不同，
不能只根据 `colorspace` 名称选择 sRGB 解码。公式与字段语义见
[Linux V4L2 色彩空间文档](https://docs.kernel.org/userspace-api/media/v4l/colorspaces-details.html)。

当前链路为：相机 ISP → YUYV → OpenCV 展开 YUV 量程并转 BGR8 →
入口按 BT.709 逆曲线转线性 RGB → 线性 NPZ/内存缓存 → 各自 UV 采样 → 有符号色差 → LUT。
当前 OpenCV 5.0.0 的 YUYV 路径使用 BT.601 limited-range 转换，与当前声明一致，
参见 [V4L2 后端](https://github.com/opencv/opencv/blob/5.0.0/modules/videoio/src/cap_v4l.cpp)
和 [YUV 转换实现](https://github.com/opencv/opencv/blob/5.0.0/modules/imgproc/src/color_yuv.simd.hpp)。
进入 Python 逆曲线前的 RGB 已展开到完整编码量程，不能再次扣除 YUV 的黑电平。
程序没有 Reinhard 色调映射；色差诊断图的 `0.5 + 2 * delta` 仅用于显示。

`utils/image_io.py` 统一图像读写：`load_linear_image` 返回 `H×W×3 float32 RGB [0,1]`，
旧相机 PNG/JPG 在这里解码一次，新线性 NPZ 直接加载。`save_linear_image` 保存
`linear_rgb`、`color_space=linear_rgb`、来源曲线 `rgb_transfer_function=bt709` 和格式版本 1。
它不量化为 8 位，也不产生预览图片。旧 `assets/reference.png` 也可配置为输入，在读取时解码；
当前配置使用新格式的 `assets/reference.npz`，需采集本批底色图。

采集、标注及原图预览均直接显示线性值，不做 sRGB 正向编码、色调映射或亮度归一化。
OpenCV/Qt 的 8 位画布仅做 `round(linear_rgb * 255)` 和 RGB/BGR 换序，叠加文字不写入主数据。
`uv run capture` 按 `p` 保存线性 NPZ，按 `v` 开始录像、`s` 停止。录像默认以最多
10 FPS 保存到 `assets/cali_norm_videos`，预览左上角显示已写入的帧数。每次录像生成一个
带时间戳的目录，包含逐帧线性 RGB NPZ 和记录每帧相对采集时间的 `manifest.json`。

marker 检测和光流保留原来的 8 位灰度强度：仅在检测边界从线性图恢复 BT.709 编码值。
这条适配不参与显示和色差计算，避免为了改变存储格式重新调整检测阈值。

`utils/color_difference.py` 是标定和重建共用的解码入口。对每个归一化编码通道
`E = uint8 / 255`，输出无量纲的 `L∈[0,1]`：

```text
L = E / 4.5                            E < 0.081
L = ((E + 0.099) / 1.099)^(1 / 0.45)  E >= 0.081
```

例如编码值 128 解码为约 0.261482，旧 sRGB 逆曲线则约为 0.215861。
当前实现按这台相机核对到的声明固定使用 BT.709，不从 PNG 文件名推测曲线；
更换设备或采集格式后需要重新核对。驱动声明尚未经曝光扫描实测验证，逆曲线不能
消除相机内部锐化、降噪、背光补偿、色度抽样和饱和裁剪。

颜色帧、聚合图像样本和 LUT 元数据新增 `rgb_transfer_function=bt709`，表示生成
线性 RGB 所使用的编码曲线。新旧颜色数据不能混用；没有声明或使用旧曲线的图像
样本必须从原图重新计算，不能给旧文件补字段后继续使用。原始图片、几何缓存和标注
可以保留，在当前 `input_mode: images` 配置下依次运行：

```bash
uv run calibrate-norm --config config.yaml --stage samples
uv run calibrate-norm --config config.yaml --stage fit
```

重建会拒绝旧 LUT 与新解码图像配对，也检查预计算颜色与 LUT 的曲线声明。
比较工具的 `--reuse-samples` 签名包含曲线，防止沿用旧颜色缓存。外部已经线性化的
通用两数组样本不自动标记为相机 BT.709 数据。原有色差阈值需要在重算后复核，
两种逆曲线的色差不能用一个固定倍率换算。

采集一致性检查如下；2026-11-02 的照明调整及实拍证据见 [偏蓝诊断与调整记录](color_balance.md)。已有标定资产未改写：

| 检查项 | 当前结果与影响 |
|---|---|
| 分辨率 | 当前 YAML 指定 640×480，与内参一致；实拍确认实际分辨率相同 |
| 采集格式 | 当前 YAML 指定 YUYV，共享初始化设置并回读 FOURCC；相机没有 RAW/线性 RGB，YUYV 仍有色度抽样 |
| 曝光/白平衡 | 当前手动曝光 20、自动白平衡关闭、色温 6500 K，与 YAML 一致；独立 `surface_reconstruction/run_reconstruction.py` 实时入口仍绕过共享初始化，未锁定这些控制项 |
| ISP 控制 | 当前背光补偿由 YAML 固定为 0，共享初始化设置并回读。gamma=100、gain=0、contrast=32、saturation=64、sharpness=2 为本次实测值，未由配置固定；gamma=100 不代表输出物理线性 |
| 几何内参 | `uv run calibrate-camera` 使用 7×5 带 5 个大定位圆、25 mm 间距标定板与独立的 `calibration.exposure`（默认 `auto`，窗口内可用 `A` 与 `+/-` 实时调光）采集 20 张（15 张标定 + 5 张独立验证），标定完成后同步原子覆盖 `assets/camera_calibration.yaml` 与 `reconstruction/surface_reconstruction/data/camera_params.npz` |
| 保存格式 | 新采集图片和录像帧均保存 float32 线性 RGB NPZ；旧编码图片仅在加载入口解码 |

两张原图各自建立 `surface_mask & ~marker_image_mask & unsaturated`。marker mask 对有效检测标记在灰度图与最强通道（`max(BGR)`）中按参考尺寸半径匹配精确十字连通域；对失检（`NaN`）或被整体拟合剔除的异常标记，通过拟合后的 PVC 曲面重投影位置（`fallback_pixels`）配合紧凑的参考尺寸半径圆盘屏蔽，消除黑十字漏入色差并避免按 `0.35×pitch` 过度挖洞。额外膨胀宽度为 1 px（3×3 核），标定与 `reconstruction/get_surface.py` 共用此默认值。线性 RGB 任一通道达到 1 即排除，对应原始 BGR8 的 255。

标定加载几何缓存时，从缓存原图重新检测黑框，并用现有 XYZ/UV 和参考坐标图重建三套网格的有效 mask，恢复旧分割误删的深色胶皮。marker 光度屏蔽也从缓存原图、位置及参考尺寸重建。该过程不重新拟合曲面、建立坐标图或改写缓存文件，直接作用于 annotate 和 samples。重跑 samples、fit 才会更新训练样本和 LUT；已导出的普通整体重建或 recon 输入 NPZ 仍需重新导出才能采用新 mask。

直接对入口提供的线性 RGB 分别按各自 UV 做严格四邻域双线性采样，最后计算 `observed-reference`。标注重算和样本生成不重复解码整图。保留三通道正负号，不给 marker 补色。几何 mask 保留 marker 材料位置，光度 mask 表示两侧颜色都有效。

中心通过 UV 三角形给出参数初值后唯一逆投影。球—曲面交线使用 128 个参数方向采样、向量化变号搜索及二分求根；截断、多次交叉或退化投影拒绝。有限采样仅支持可辨认的单个星形接触区。球标签覆盖最终接触轮廓的内部。整体拟合保留全部有效 PVC 膜 marker（由 `SurfaceModel` 自带鲁棒异常点剔除处理偶发误检）。法向标定的背景检查按 `normal_calibration.background_contact_exclusion_margin_px` 外扩接触轮廓，当前为 40 px。

球心由真实半径、位置和法向压入量直接构造。先在中心射线选择唯一球冠分支，再将 minus/plus 分支锁定整张图片。每个颜色点沿同一个当前 UV 的射线求真实球面交点，法向转换成共用局部基的坡度。

最终只用同一个 sample mask 提取颜色、坡度、st、原生参数和图片索引。

整图验证按图片 key 排序后用种子 42 打乱，默认留出 20%，至少一张验证图、一张训练图。颜色范围、节点和缺节点补全仅使用训练组。验证直接调用原始 LUT 插值，不应用推理的零色差保护或无接触覆盖。默认要求每张验证图角度 RMS ≤5°、原始色差超训练范围比例 ≤0.05。

`normal_calibration.method` 同时选择拟合和重建读取方法。`table` 保留原离散建表；`mlp3` 输入线性色差；`mlp5` 输入色差和冻结 st；`mlp6` 输入色差和同局部切基的曲率张量三个分量；`mlp8` 同时输入色差、st 和曲率。MLP 为三个 32 节点 tanh 隐藏层和线性 p/q 输出，训练组内按图片早停，外层验证图独立评估。

配对 MLP8 训练和整图留出验证统一使用 `normal_calibration.contact_core_radius_fraction`（默认 `0.65`），按中心切平面投影距离与几何参考半径之比 `u = r_perp / a_geom ≤ α` 截取刚性贴合核心区。训练按 `normal_calibration.background_zero_slope_ratio`（默认 `0.25`，约占总样本的 20%）从每帧排除区外采入零斜率背景样本。留出验证以核心区 `u ≤ α` 统计法向角误差并执行逐图通过门槛，同时报告背景假斜率（`background_false_slope`）。

`optical_anno` 复核卡、`probe` 预览、`optical_anno_precise` 审核预览和接触核心样本诊断读取同一个比例。`optical_anno_precise` 按 `normal_calibration` 中的分段深度策略解耦背景与 LUT 训练数据：通过光场审核的空悬帧（全有效胶面）和超深压入帧（`lut_max_indentation_depth_mm < depth < background_max_indentation_depth_mm`，默认 `4.5–6.0 mm`）仅用于背景光场拟合，`0 < depth ≤ 4.5 mm` 接触帧同时用于背景和 LUT 训练（LUT 监督区按 `contact_core_radius_fraction` 取 Hertz 刚性贴紧核心 `u ≤ α`，8.2 mm 下为 `0.65`），`depth ≥ 6.0 mm` 的 `beyond_surface` 帧同时排除；当压入深度超过 `deep_contact_depth_mm`（默认 `3.0 mm`）时背景保护圈放宽至 `deep_background_contact_exclusion_margin_px`（默认 `60 px`）。独立法向评估 `experiments/normal_validation/run.py` 与 `optical_anno_precise` 独立验证统一按刚性贴合核心区（`||xyz - c_gt|| < R` 且 `u ≤ α`）评测法向角 RMS 及固定真值球心径向 RMSE。细节见 [MLP 调研与实现](mlp_lut_research.md)。

`optical-train` 的背景拟合、整帧留出和 24 帧实测背景实验共用球体投影保护区。将整球轮廓投影并填充到原图，按像素到该区域的最短欧氏距离排除 `d ≤ 40 px` 的点，阈值读取 `normal_calibration.background_contact_exclusion_margin_px`。训练和留出使用标注几何给出的球心及半径，实测实验使用测量球心及 3 mm 半径。球体投影包住几何接触区，适合作为背景采样的保守边界。

背景和法向实测评估默认读取 `assets/camera_measurement_transform.json`，用 `T_measurement_to_camera` 将 WinRDS 测量球心转换到相机坐标系，长度单位为 mm。其他测量批次可通过 `--transform` 指定对应的手眼标定文件。

背景真值取当帧实拍的线性 RGB，四个双线性邻点均须位于黑框内并避开球体投影保护区、marker 和饱和像素。`normal_calibration.checks.background_right_edge_defect` 在 640×480 原图的 `y = [201, 246)` 内沿逐帧黑框右缘内缩 18 px，供背景 RGB 误差和背景假斜率验证共用。`validation.json` 和 `training.json` 记录选区、总体与逐帧误差及卷边剔除点数。

每次 fit 在 `lut/<方法>/<版本>/` 保存训练模型与验证 JSON；逐图角度、颜色越界及有效预测比例全部通过后，才用全部 accepted 样本重训并更新该方法的 `current.json`。冻结网格与坐标图保存在同一版本；网格按 reference 的 observation 形状重新生成，不沿用旧网格。失败候选和配套网格仍保留，默认重建继续使用此前通过的版本。

MLP 模型按光度、特征有效性及材料域 `[0, 1]` 选择可用坡度，超出训练 RGB 包围盒的点直接使用连续网络平滑外推；训练 RGB 极值保留在模型中供验证报告统计越界比例。

发布前检查 reference 与 LUT 的坐标编号、参考图和坐标约定一致，并先完整写好两个临时文件，再分别替换最终 LUT 和采样网格。验证、reference 检查或临时文件写入失败时保留已发布的两个文件。旧两数组外部样本没有 reference 几何，只生成标记为未验证的 LUT，不更新采样网格。

图片 `fit` 只发布模型、材料网格和验证 JSON，不自动导出检查 PNG。需要独立科学分析时可显式运行以下工具：

```bash
uv run python -m calibrate.visualize_norm --config config.yaml
```

验证失败的诊断 LUT 也可通过 `--calibration PATH` 生成全部图表，但须附带失败验证报告及同名 `_train.npz`。图表统一标记 `FAILED | diagnostic LUT; not published`，`summary.json` 记录验证状态、报告、有效节点数和保留样本数；该操作不发布 LUT，也不更新重建使用的采样网格。

程序读取全样本 LUT、同名 `_train.npz`、聚合样本及配套 `frames/overall` 缓存，不重新训练或打开 GUI。可用 `--calibration`、`--samples`、`--work-dir`、`--output-dir` 覆盖路径。输入须为通过验证的图片 LUT，或附带失败报告的诊断 LUT；旧两数组外部样本没有空间图和独立验证信息。

不良映射图使用拟合及剔除前的球面标签 p/q：对所有无序样本对（包含同图与跨图），若有符号线性 RGB 欧氏距离 ≤色差阈值，且公共局部坐标约定下 `normalize([-p,-q,1])` 的法向夹角 >角度阈值，将两端样本都标红。默认阈值分别为 0.01 和 20°；通过 `--color-distance-threshold` 和 `--normal-angle-threshold-degrees` 调整。一个点只要参与任意冲突对即计为不良点；点数与配对数分别记录，不只查询最近邻。图中 q 轴向下增大，与参考图一致，p/q 数值符号不变。

使用原始标注圆盘重新标定的 deep 结果位于 `assets/normal_calibration_comparison/deep_full_disk/`，原 deep 结果保留作对照。重新绘图示例：

```bash
uv run python -m calibrate.visualize_norm \
  --calibration assets/normal_calibration_comparison/deep_full_disk/normal_lut.npz \
  --samples assets/normal_calibration_comparison/deep_full_disk/normal_samples.npz \
  --work-dir assets/normal_calibration_comparison/deep_full_disk \
  --color-distance-threshold 0.01 --normal-angle-threshold-degrees 20
```

| 输出 | 内容 |
|---|---|
| `color_difference/000000.png` | 原图像素位置的有符号色差预览及线性 RGB 三通道色差；预览为 `0.5 + 2 * delta`，黑色表示无效 |
| `pq_mapping/000000.png` | 最终 LUT 查询得到的 p、q、坡度模长；球面真值 p、q 和仅在配对样本区计算的法向角误差 |
| `color_pq_mapping.png` | 以三个 RGB 色差通道为坐标、分别以预测 p/q 着色的三维映射示意；最多均匀显示 6000 个样本 |
| `lut_slices.png` | 分别固定 ΔR、ΔG、ΔB 为 0 的完整 LUT p/q 切片，包含补全节点 |
| `calibration_summary.png` | 最终 LUT 的拟合散点和角误差分布，以及训练组 LUT 在留出图片上的 p/q 散点和逐图 RMS |
| `pq_ambiguities.png` | 球面标签的 p/q 分布，不良映射点标红；大坡度数据另附中央区域放大图，仅输出 PNG |
| `ambiguities.npz` | 完整样本色差与坡度、图片索引、不良点 mask、冲突对索引、逐对色差距离和法向夹角、两个阈值 |
| `summary.json` | 本批图片索引、完整图片 key、图像路径及拟合/独立验证统计 |

p/q 是局部正交切向基下的无量纲坡度，所有预测都调用原始 LUT，不应用重建阶段的零色差保护或无接触覆盖。逐图 p/q 图展示最终全样本 LUT；独立留出验证使用 `_train.npz`，与 `validation.json` 的分组保持一致。编号按聚合样本中的 `image_paths` 顺序，完整对应关系见 `summary.json`。

空间图通过现有 UV 映射回原图，并裁剪到可见曲面附近。色差及 p/q 色标在本批图片间一致；角误差图以本批 RMS 阈值作为显示上限，超出值使用顶端颜色并由色条箭头标明，不参与重新判定有效性。图像回投只用于显示，统计直接在原始材料网格样本上计算。旧批次缓存按编号排除；输入不配套或生成失败时保留原报告。报告目录内出现无关文件时拒绝覆盖。可视化失败会明确报错，已发布 LUT 的验证状态保持不变。

`calibrate.analyze_ambiguities` 进一步分析不良点的色差符号、强度、倾角、图片及接触圆内位置，比较图像域的局部法向平滑性，并检查每个不良点颜色邻域内的坡度分支：

```bash
uv run python -m calibrate.analyze_ambiguities \
  --work-dir assets/normal_calibration_comparison/deep_full_disk \
  --color-distance-threshold 0.01 --normal-angle-threshold-degrees 20
```

默认输出到本批目录的 `ambiguity_analysis/`：PNG 展示统计规律、原图中的不良点、局部 p/q 分支、外围分支支撑及改进实验；`analysis.json` 记录定义、源文件哈希和完整统计，`samples.csv` 保存逐点诊断。颜色图统计不良点比例，不使用红点数量代替风险；另记录每个近色邻居的冲突比例，避免混淆样本密度与歧义。

分析通过 `image_key` 匹配逐图样本和 `frames/`、`overall/` 缓存。缓存文件名沿用原始图片序号，跳过部分标定图时允许出现编号空缺。

局部颜色球以不良点为中心、RGB 距离为半径，因此不同球可以重叠，分类数不代表独立板块数。原颜色球的连通分量描述保留在 `neighbourhood_classification`：法向图用 ≤10° 的边连接样本，并记录 7.5°、10°、15° 连边阈值的敏感性；其中少于 6 点只描述原颜色球内的数量。正式的“主支撑簇／多分支重叠”分类使用下面的外围扩展证据，不以原颜色球点数停止分析。

少于 6 点只描述原颜色球内的数量，不停止分析或删除样本。对全部冲突对，继续以两端色差中点查询 2、3、4 倍色差阈值的外围邻域，并排除两端各自的原颜色球，防止冲突点和原邻域给自身提供支撑。分别记录外围法向与两端法向相差 ≤原法向阈值一半的点数、图片数、其他图片数、最近色差距离和外围最小法向差。`branch_continuation.csv` 保存全部逐对、多尺度证据，`branch_continuation.png` 展示两支都有外围支撑和仅一支有支撑的实例。此处用已知端点法向追踪候选分支，不是无偏预测验证；外围没有支撑也不自动等于错点，可能是覆盖不足或分支变化快。

扩展分类默认使用 3 倍色差阈值的外围半径。设两支的外围支撑点数为 A、B：总支撑大于零且 `max(A,B)/(A+B) ≥ 0.8` 时记为 `main_support`（主支撑簇），否则两支都有支撑时记为 `multiple_branches`（多分支重叠）；均无支撑才记为 `no_outer_support`。没有最少 6 点或最少 3 点的门槛。`--dominance-fraction` 可调整主支撑比例；报告同时比较 0.7、0.8、0.9，以及三个扩展半径。支撑锥的半角为原法向阈值的一半，而冲突对法向差严格大于原阈值，因此两锥不会重复计数。

一个不良点可能与多个点冲突：只要与任一冲突点形成多分支重叠，逐点分类就记为多分支重叠；其余存在主支撑关系的点记为主支撑簇。每个点只计数一次，同时保留混合关系及强支／弱支角色。`branch_classification.png` 展示色差与 p/q 分布和扩展半径敏感性；`branch_classification_pairs.csv`、`branch_classification_points.csv` 分别保存逐对与逐点结果，完整统计位于 `analysis.json` 的 `branch_continuation.expanded_classification`。原球面标签、LUT 和样本均不修改。支撑比例反映采样密度，不代表标签正确概率；报告另记图片数判据是否一致、是否有多图支撑及跨尺度稳定性，不能仅据主支撑分类删除弱支。

改进实验比较现有 LUT、仅颜色的单位法向插值、加入材料位置的插值，以及删除全部不良训练点后重建 LUT。插值在 `[ΔR,ΔG,ΔB,weight*s,weight*t]` 中查近邻，按距离平方倒数加权单位局部法向后归一化；st 是无量纲材料位置，不作为物理距离。权重与邻居数仅由原训练组内部逐图留出选择，再评估原来的独立留出图片；删点也只使用训练组配对。`remedy_predictions.npz` 保存留出预测，`experimental_position_model.npz` 保存训练组的位置条件原型。原型尚未接入重建，分析不修改已发布的 LUT、配置或已有重建结果。验证仍基于球面标签，无法单独判定真实光学多值和标签偏差。

`calibrate.compare_norm` 分别标定 `assets/cali_norm_pics(deep)` 和 `assets/cali_norm_pics(shallow)`，沿用当前底色和各图已有标注。两组使用同样的 LUT 参数，结果隔离保存在 `assets/normal_calibration_comparison/{deep,shallow}/`，不覆盖重建所用模型。

```bash
uv run python -u -m calibrate.compare_norm --config config.yaml
```

比较包括逐图留出、各取 8 张训练图的 10 轮共同测试、按球面标签倾角分段的误差、样本支撑、异图近色标签一致性及颜色扰动敏感度。颜色距离统一使用绝对线性 RGB 欧氏距离；近色标签比较在公共局部坡度基下进行，不直接比较不同曲面点的相机法向。`comparison.json` 包含指标定义和全部统计，两个 CSV 保存逐图及逐轮结果，三个汇总 PNG 展示对照。`--reuse-samples` 只在输入文件和配置哈希一致时复用已生成样本。

在上述比较完成后，可运行混合标定实验：

```bash
uv run python -u -m calibrate.compare_mixed_norm --config config.yaml
```

全部图片在同一参考坐标图下重新生成样本，逐图确认数值与单组标定一致，混合 LUT、配套网格和可视化保存在比较目录的 `mixed/`。实验沿用原比较的 10 轮留出图：`mixed8` 使用 4 张 deep 和 4 张 shallow，与两种单组 8 张模型比较；`mixed16` 使用留出图之外的两组各 8 张训练图，单独评估额外数据的收益。测试图始终排除在所有模型的训练集之外。`mixed_comparison.json`、`mixed_common_test_rounds.csv` 和 `mixed_common_tests.png` 保存完整指标、逐轮结果和对照图；其中混合逐图留出使用 20 张训练图，不能当作控制训练数量的实验。原标定及单组比较产物保持不变。`--reuse-samples` 依据源文件哈希复用混合样本。

## 5. 输出与缓存契约

原始拍照文件保存在 `assets/cali_norm_pics/`，法向标定的缓存、标注和样本保存在 `assets/normal_calibration/`。所有模型版本、配套网格和拟合验证保存在 Git 忽略的 `lut/`；显式运行 `compare` 时生成五方法对照。照片扫描同时排除缓存和模型目录。

```text
assets/normal_calibration/
  manifest.json
  reference_surface.npz
  reference_coordinates.npz
  prepared/000000.npz
  overall/000000.npz
  frames/000000.npz
  manual_regions.yaml
  normal_samples.npz
  lut_sources.json
  lut_source_images/
  verification/report.csv
  verification/validation.json

lut/
  table/current.json
  table/<版本>/normal_lut.npz
  table/<版本>/normal_lut_train.npz
  table/<版本>/lut_material_grid.npz
  table/<版本>/reference_coordinates.npz
  table/<版本>/validation.json
  mlp3/<版本>/...
  mlp5/<版本>/...
  mlp6/<版本>/...
  mlp8/<版本>/...
  comparisons/<版本>/comparison.json  # 显式 compare 时生成的测试产物
  comparisons/<版本>/comparison.png
  legacy/                         # 历史模型精确归档
  migration_manifest.json         # 原路径、归档路径及 SHA-256
```

每图对应一个六位索引缓存名和一行报告；manifest 固定记录索引、完整相对 key、源路径和参考路径。失败使用稳定 reason code，并排除出训练。历史检查图片可保留，新流程不自动生成或清理它们。

| 文件 | 关键内容 |
|---|---|
| 坐标图 v2 | UUID、`domain_kind`、原生轴/范围、累计弧长、行列总长和 st 表，float64，只保存数组 |
| 图片标定几何 v5 | 接触面的三套 XYZ/UV/coordinates/st/mask、marker 曲面 16×3 系数、`contact_offset_mm`、`domain_kind`、相机、模板、`observed_linear_rgb` 浮点整图/区域、marker 观测与尺寸、颜色声明、拟合信息和 geometry_stage；旧缓存须重新 prepare |
| prepared | `geometry_stage=initial`，当前观测整体拟合；不允许直接训练 |
| overall | `geometry_stage=final`，含 `marker_fit_valid` 和最终系数 |
| frames | 最终 XYZ/UV/st/原生参数、参考/当前颜色和有符号差、几何/光度/sample mask、球面坡度/法向/球心/根分支与诊断 |
| 样本 v1 | 逐点颜色、坡度、图片分组、st/原生参数、局部法向与切向基，参考背景和几何模型 |
| LUT v5 signed | 坡度、方差、原始节点计数/有效性、颜色范围及 Unicode JSON metadata |
| 冻结采样网格 v1 | 每次图片 fit 通过后从同批 reference 重建；规则 st、float64 原生材料坐标、坐标编号、相机、模板和参考来源 |

`xyz / uv / coordinates / st / valid_mask / geometry_valid_mask` 是 observation 网格别名。
较低分辨率 geometry 网格使用 `geometry_grid_valid_mask`，避免覆盖 observation 的 mask；缓存加载兼容旧字段。
`*_coordinates` 始终为原生 a,b，不保存归一化 st 到该字段。

全部 NPZ 使用 `allow_pickle=False`，不保存 object 数组。系数、相机、坐标图和冻结逆采样网格用 float64；普通几何采样网格、颜色和坡度用 float32；mask 用 bool；字典用 Unicode JSON。缓存通过模板和系数恢复曲面，不重新拟合缓存 XYZ。

所有新几何文件声明 `coordinate_kind=reference_arclength`、`coordinate_chart_id`、相对当前 NPZ 的 `coordinate_chart_file`、`frame_convention=st_grid_columns_rows`。颜色/图像样本还声明 `residual_domain=material_grid`、`color_space=linear_rgb` 和 `rgb_transfer_function=bt709`；图像 LUT 将曲线声明保存在 metadata 中。

## 6. 局部推理

局部推理先读取 LUT 元数据，再检查输入的坐标身份、基约定和颜色域。输入包可以直接使用 `frames/*.npz` 中的最终几何与曲面色差。

自备 NPZ 可传 `color_residual_grid`，或 `observed_color_grid / reference_color_grid`，并提供 `photometric_valid_mask`。原图模式必须提供各自的 `uv / reference_uv`、相同材料身份的 `st / reference_st` 和 `material_coordinates / reference_material_coordinates`，以及两侧 surface/marker mask（或显式 source_valid_mask）。原图各自采样后再相减。新坐标路径拒绝全图预先相减的 `residual_linear_rgb`。

所有 LUT 统一采用原始有符号色差约定（`rgb_residual_alignment=none`）；加载时拒绝旧的 `per_frame_channel_median_v1` 产物。

局部位移的基准是输入包的 `xyz`。普通 `reconstruction/get_surface.py` 流程中，它来自当前形变帧的 marker 整体拟合。求解使用该曲面的法向和曲率，输出为 `xyz_out = xyz + displacement * normal`；位移单位为 mm。参考图的整体重建用于冻结材料坐标和配对参考颜色，此处不通过参考 XYZ 相减来计算位移。因此，若当前整体拟合已吸收一部分按压形变，局部位移表示对该拟合曲面的修正，不能直接当作相对未按压曲面的总位移。

`local_reconstruction.zero_color_protection` 在查询 LUT 后分别处理正、负色差。
`inner_radius / outer_radius` 控制正方向，`negative_inner_radius / negative_outer_radius` 控制负方向，
四个参数均填写非负幅值；省略负方向参数时分别继承正方向值，兼容旧配置。

令正向幅值 `P=max(0, max(dRGB))`、负向幅值 `N=max(0, max(-dRGB))`。
两侧分别计算 `t=clip((幅值-inner)/(outer-inner), 0, 1)` 和 `h(t)=t²(3-2t)`，
取两侧响应的较大值 `A`，将 LUT 的两个坡度一起乘以 `A`，保留坡度方向。
这样混合正负 RGB 中的有效变化不会被另一侧较大的原始幅值掩盖。

当前配置将四个半径均设为 `0.0`（关闭整层零色差保护），推理直接使用连续零锚定 MLP8 输出的完整坡度以保证球冠几何精度；如需为旧版离散 LUT 或高噪场景重新启用，可将正/负方向的 `inner_radius / outer_radius` 设为正值（零色差先验在两侧均落入归零区时置坡度为 `0`、置信度为 `1`，marker、饱和或其他光度无效点保持置信度 `0`）。

局部重建的颜色方程等权参与最小二乘，仅按几何与光度 mask 决定是否入解，不按置信度筛选，也不乘置信度或面积权重。置信度仅保存到 NPZ 作诊断，不参与求解或预览绘制；改变置信度不会改变位移。孔洞仍按物理距离建立连续性方程，显式可信无接触点的软零位移约束保留 `sqrt(lambda)` 系数；两者均不使用置信度。

同一方向的两个半径均为 `0` 时，该方向的非零分量不应用保护；四个参数均为 `0` 时关闭整层保护。
只要仍有方向启用保护，零色差仍按零坡度先验处理。
调整阈值只需重新运行重建，无需重新标定；不会直接把这些点的位移截成零。
原始 LUT 方差保留为独立诊断量，置信度 `1` 表示施加了零坡度先验。
LUT 构建时的零色差锚点、单参数筛选泊松阻尼与显式 `trusted_no_contact_mask` 软锚定是独立机制。GPU 局部求解器按 `local_reconstruction.screened_poisson_lambda_per_mm2`（当前默认 `0.005` mm⁻²，对应 Winkler 弹性基底衰减长度 $L = 1/\sqrt{\lambda} \approx 14.1\text{ mm}$）在全体内部未知量上施加弱筛选泊松项 $\sqrt{\lambda}\, d = 0$，抑制远场长波低频漂移；当输入包显式提供 `trusted_no_contact_mask`（如实时启动帧基线）且 `no_contact_constraints.enabled` 为 `true` 时，叠加权重 `displacement_zero_lambda_per_mm2`（默认 `0.25` mm⁻²）的远场软零位移锚定，与筛选泊松项合并为每像素单条对角行。单图压入分析的球冠深度扫描（`indentation_analysis.depth_scan`）采用连续 6 步 3D 球心稳定性门控（`center_drift_tol_mm: 0.025`），兜底优先选择最小球心漂移窗口。 轨迹视频使用 `experiments/indentation_analysis/tracking.py` 跟踪球冠选区并拟合球心。独立验证录像按相同的点云追踪方法定位，在拟合球心和基准曲面共同确定的 Hertz 核心内评估形状，并单列标注核心的对照。`experiments/video_evaluation.py` 根据 `video_evaluation` 配置完成测量时间配对与延迟扫描。

未知位移覆盖固定环内侧的几何内部；颜色方程只覆盖光度有效点。真正几何外边界及紧邻内层固定为零位移，使外沿向内的单侧差分坡度为零，固定环输出零局部坡度，`boundary_mask` 标识固定点。marker 孔洞通过几何四邻域加权连续性连接，不作为固定边界；内部缺失区输出法向从重建 XYZ 推断，另存 `inferred_mask`，光度 confidence 仍为零。没有有效内部颜色方程时拒绝求解。

重建保存时加 `--show` 或 `--preview-output` 会直接显示同一结果，不需要重新加载输入包、配置或 LUT。

窗口仅显示两张图：相机坐标系中的三维曲面、局部法向位移图，不绘制置信度图。三维曲面按局部位移着色，XYZ 与位移单位均为 mm；正位移沿整体基准法向。三维坐标轴保持相同物理尺度，可用鼠标拖动旋转。二维图的行列是材料采样网格索引，灰色表示无效几何，marker 处仍显示求解出的位移。预览只读取 `xyz_out / displacement / valid_mask`，不要求 NPZ 含置信度字段。

二维位移图的显示框按曲面实际宽高比设置，不按网格列数与行数决定比例。
分别累加行、列相邻有效 XYZ 的三维距离，并取各条曲线长度的中位数作为代表宽度与高度；
缺失段按同条曲线的可见平均步长估算。该比例用于整个显示框，不表示弯曲曲面能严格无失真地展开到平面。

完整重建默认将结果 NPZ 保存到 `reconstruction.output_dir/pc/`，目录自动创建，并在 `assets/reconstruction/pics/` 保存与 NPZ 同名的预览 PNG。
显式 `--output` 指定结果路径；加 `--show` 或 `--preview-output` 打开或导出窗口图。

旧 v1 几何和 v4/v5 LUT 可按旧模板参数路径读取。局部求解使用 JAX CUDA，沿用输入包声明的坐标约定。

## 7. 单张图片完整重建

整体重建、局部重建和预览均位于 `reconstruction/`，`reconstruction/recon.py` 为完整流程入口，命令为 `uv run recon`。
完整重建需要 JAX CUDA 设备，`local_reconstruction.linear_solver` 选择 GPU 上的局部线性求解器。

```bash
uv run recon --config config.yaml \
  --image assets/cali_norm_pics/capture_20261016_184356_361449.npz
# 可指定结果路径并显示预览：
uv run recon --image input.png --output assets/reconstruction/pc/result.npz --show
```

配置段 `reconstruction` 指定 `reference_image`、`calibration_file`、`output_dir` 和 `match_surface_aspect`；模型与同目录材料网格、参考图组成配对标定。
程序用参考图固定 marker ID，独立拟合当前曲面，按与 LUT 配套的材料网格分别采样两张图，
然后调用相同的局部求解和保存函数。默认在 `output_dir/pc/` 保存 `<图片名>_local_result.npz`，在 `assets/reconstruction/pics/` 保存同名 PNG，不生成中间输入包。
相机、模板、材料身份及颜色约定不一致时拒绝使用；不自动训练或替换 LUT。

`lut/<方法>/<版本>/lut_material_grid.npz` 随图片法向标定的最终模型发布，
每次从同批 reference 坐标图生成，基准尺寸取本批 reference 的 observation 网格。
默认 `match_surface_aspect: true`：按当前整体曲面三维曲线的代表宽高确定求解网格，
长边点数取 observation 配置的较大维度，短边间隔数取长边间隔数乘物理短长比后四舍五入。
冻结逆网格在共同规则 st 上插值原生参数，参考与当前 XYZ、UV、颜色均重新计算；重建期间 LUT 与网格文件不变。
也支持匹配 LUT 的完整参考弧长图，直接反解新网格。
设为 `false` 时严格使用 observation 行列数。
旧批次的原始 17 张标定照片及参考图保留在 `lut_source_images/`，来源记录不作为当前 LUT 的配套声明。
过期光场素材、模型、实验、测试重建结果和未使用的训练检查点已清理；
当前法向标定资料、新批次标定照片与相机标定保留。
完整配置和命令见 [重建模块说明](../reconstruction/README.md)。

## 8. 模块职责

`calibrate/` 顶层保留标定与质检命令的参数解析和流程选择，实现统一放在 `calibrate/utils/`。后者使用仓库根目录 `utils/` 中的通用几何、数据和数值工具；实现模块不反向依赖命令入口。

| 位置 | 职责 |
|---|---|
| `reconstruction/recon.py / reconstruction/pipeline.py` | 单张图片的整体曲面、颜色配对和局部重建编排 |
| `calibrate/calibrate_camera.py` | 单目相机一键标定 CLI，支持实时采图自动标定与 `--from-images` 离线重标定 |
| `calibrate/calibrate_stereo.py` | ZED 双目相机标定 CLI，支持实时采图自动标定与 `--from-images` 离线重标定 |
| `calibrate/calibrate_norm.py` | 法向标定 CLI，解析参数并选择阶段 |
| `calibrate/visualize_norm.py` | 法向标定可视化质检 CLI |
| `calibrate/analyze_ambiguities.py` | 色差/法向歧义诊断与改进实验 CLI |
| `calibrate/utils/coded_circle_board.py` | 7×5 带 5 个大定位圆标定板的公共检测、亚像素精化、后台取帧与预览叠加 |
| `calibrate/utils/camera_calibration.py` | 单目相机 15 标定 + 5 验证、异常帧剔除、一键采集验证界面及 YAML/NPZ 同步覆盖 |
| `calibrate/utils/stereo_calibration.py` | 双目联合标定、立体校正、极线与三角化间距验证及 YAML/JSON 保存 |
| `calibrate/utils/norm_pipeline.py` | 图片准备、缓存、重拟合、颜色/标签组合、样本和整图验证 |
| `calibrate/utils/manual_norm_regions.py` | 接触语义和三面板回调适配，由法向标定的 annotate 阶段调用 |
| `calibrate/utils/visualize_norm.py` | 色差、p/q 映射、LUT 切片及拟合/独立验证报告生成 |
| `calibrate/utils/analyze_ambiguities.py` | 歧义统计、分支支撑分析和改进实验报告生成 |
| `reconstruction/surface_reconstruction/markers.py` | 黑框区域、marker 检测与光度屏蔽 |
| `reconstruction/surface_reconstruction/tracking.py` | 完整网格初始化与固定 ID 跟踪 |
| `reconstruction/surface_reconstruction/surface.py` | 双三次拟合与 BicubicSurfaceAdapter |
| `reconstruction/surface_reconstruction/run_reconstruction.py` | session、provider 和独立调试入口 |
| `utils/surface_geometry.py` | 参数曲面协议、共用局部几何、法向/坡度转换 |
| `utils/surface_sampling.py` | 精度保持的四邻域采样和解析 Jacobian |
| `utils/surface_coordinates.py` | 弧长积分、冻结坐标图、正反解与多分辨率缓存 |
| `utils/surface_projection.py` | 相机、投影、射线与唯一曲面逆投影 |
| `utils/sphere_geometry.py` | 双根求交和球冠选择 |
| `utils/sphere_contact.py` | 位置/深度驱动球—曲面交线及相机投影 |
| `utils/region_annotations.py` | 通用区域数据、YAML、边界和 mask |
| `utils/annotation_editor.py` | 仅依赖回调的通用编辑器 |
| `utils/annotation_window.py` | 固定图像范围的标注窗口，屏蔽导航缩放并转换鼠标与键盘事件 |
| `utils/image_io.py` | 线性 NPZ 图像读写、旧图入口解码、直接线性显示与检测适配 |
| `utils/color_difference.py` | BT.709 逆传递、有符号色差与色差示意 |
| `utils/normal_mapping.py` | LUT 数据、构建、原始查询 |
| `utils/reconstruction_interface.py` | 三套网格和坐标类型 |
| `reconstruction/get_surface.py` | 整体曲面导出、材料坐标文件适配与旧接口兼容 |
| `reconstruction/viewer.py` | 局部重建 NPZ 的三维曲面、彩色位移和浮雕预览；由保存函数调用 |
| `reconstruction/relief.py` | 在位移网格上补齐 marker 遮挡区域并生成灰度浮雕光照 |
| `slope_color_audit.py` | 独立离线诊断：对照色差和坡度，统计位移正负交界，输出图、CSV、JSON；不参与主流程 |

底层 utils 不反向导入 calibrate，不读配置、不创建 GUI、不读取 provider 的隐式状态。采集工具保留，曲面有效域由黑框内部轮廓提供。仓库不包含背景光场生成算法。

`slope_color_audit.py` 要求旧式成套输入：原图、整体几何 NPZ、`*_recon_input.npz` 和 `*_local_result.npz`，并使用能复现结果的 LUT 与保护参数。
当前单图入口只保存最终结果，不能仅凭它执行完整审计；此工具保留用于已有输入包的分析。

## 9. 开发验收

```bash
uv run python -m unittest discover -s tests -p test_color_difference.py -v
uv run python -m unittest discover -s tests -p test_norm_calibration_pipeline.py -v
```

算法和行为变化应检查弧长/坐标闭环、独立颜色采样、球面几何、缓存复用与分组验证隔离。实际数据运行后查看交互标注、`report.csv` 与 `validation.json`；不依赖自动导出的检查 PNG。测试运行结果以本次交付说明为准。

`assets/`、模型、训练数据、缓存和输出为本地资产，不纳入 Git。验收模块 `tests/test_norm_calibration_pipeline.py` 单独解除测试目录忽略，便于版本管理。
