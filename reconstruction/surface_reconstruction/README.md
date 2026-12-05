# 单目柔性曲面重建

通过纸片上的十字标记与已标定的单目摄像头，估计纸片的三维曲面。适用于柔性视触觉传感器的曲面重建实验。

程序支持线性 NPZ 图片、逐帧 NPZ 录像目录、旧图片/视频文件和摄像头输入。相机与纸片的相对位置可变化，初始纸片可弯曲，不依赖固定平面参考帧。当前版本为研究原型，面向平滑弯曲和有限扭转；三维绝对精度尚需实物真值验证。

## 1. 实验条件

| 项目 | 当前配置 |
|---|---|
| 相机 | 已标定单目相机，640×480 图像 |
| 标记模板 | 8 行×6 列，共 48 个十字，按行编号 0～47 |
| 标记间距 | 横向 3 mm、纵向 6 mm，覆盖 15×42 mm |
| 表面假设 | 近似不可拉伸，标记不相对纸面滑动 |
| 初始化 | 需要完整、清晰、可排序的网格及可检测的纸张内框；不要求放平 |
| 持续重建 | 当前 48 点模板至少需要 32 个有效观测，且覆盖足够区域 |

相机移动不改变相机内参；更换镜头、变焦、改变图像裁剪或成像模式后，必须重新检查标定。输入尺寸不匹配时程序报错，不自动缩放。

## 2. 安装与快速运行

本模块位于主仓库的 `reconstruction/surface_reconstruction/`。在仓库根目录安装并运行，依赖以根目录 `pyproject.toml` 为准：

```bash
uv sync
```

`requirements.txt` 保留独立整体重建实验使用的依赖版本记录。NumPy、SciPy 和 OpenCV 负责 marker 检测与曲面参数拟合，JAX CUDA 计算导出的整体曲面网格。运行这一入口需要可用的 JAX CUDA 设备。


打开摄像头：

```bash
uv run python -m reconstruction.surface_reconstruction.run_reconstruction --video 0
```

Windows 也可双击 `start.bat`，默认打开配置中的摄像头。启动器优先使用仓库根目录的 `.venv`，否则使用当前环境的 `python`，不含特定电脑路径，不自动安装依赖。

预览左侧是实际标记检测与编号，右侧是去除整体姿态后的曲面。按 **Esc** 退出，按 **R** 重新初始化编号。视频文件按计算速度处理，预览并非原速播放器。

保存相机看到的第一帧有效重建图片，并在保存后退出：

```bash
uv run python -m reconstruction.surface_reconstruction.run_reconstruction --video 2 --snapshot --no-preview --no-record
```

图片保存在本次结果目录下，文件名为 `surface_snapshot.png`，例如 `reconstruction/surface_reconstruction/output/camera_2/surface_snapshot.png`；已有同名结果目录时会创建带时间后缀的新目录。图片左侧为 marker 检测，右侧为曲面形状；图中列出模板中心的相机坐标 XYZ、到相机原点的三维距离及曲面采样点的相机 Z 深度范围，单位均为 mm。局部 Z 表示去除整体姿态后的曲面高度。初始化需检测到完整网格；相机编号可根据设备调整。

初始化失败时，左侧会显示全部原始十字候选：蓝框是检测区域，黄框是候选连通域，红色十字是加权中心。候选编号仅用于检查检测结果，不是模板点 ID。

也可以只运行十字检测，不进入网格排序和曲面求解：

```bash
uv run python -m reconstruction.surface_reconstruction.markers --video 2
uv run python -m reconstruction.surface_reconstruction.markers --image path/to/frame.npz
```

候选图和阈值图只在窗口显示，按 **Esc** 或 **Q** 退出；不保存检查 PNG，也不再提供 `--save-dir`。原图背景直接显示线性 RGB，检测内部使用原来的 8 位灰度强度。

十字搜索不依赖固定图像横坐标。检测器先将线性 RGB 按 BT.709 编码为 BGR8，再转灰度；先用边缘附近的黑框与胶皮灰度细化闭合内框，恢复与黑框连通的深色胶皮，保留真实凹形边界；再按实际内部轮廓距离和十字尺寸生成搜索 mask，排除边框反光。对二值化造成的短缺口，只在碎片满足十字臂结构时恢复候选，供光度遮罩使用的组件仍取原始二值前景；胶皮区域 mask 保留完整轮廓，中心和组件仍使用原图坐标。

重复十字可能让光流跳到相邻格，即使往返误差很小。关联先检查实际候选支持的稳健整体运动，释放跨格错配后重新匹配；整体运动存在周期歧义时，结合未使用候选比较匹配支持度。无法可靠判定时保留上一帧状态，不把预测位置作为有效观测。

更换参考图或机位后，先用上述 marker 调试命令检查候选图。初始化仍要求完整 48 点网格，最多支持剔除 2 个多余候选；不得补造缺失标记。真实试采回归验证了最右列十字完整保留，同时拒绝相邻边框反光。

## 3. 项目结构

```text
reconstruction/surface_reconstruction/
├── run_reconstruction.py    # 主链 provider、独立输入、调度与结果保存
├── start.bat                # Windows 便捷启动
├── config.json              # 相机、数据路径与求解参数
├── requirements.txt         # 独立运行依赖及验证版本
├── markers.py               # 区域检测、候选可视化、十字中心检测、网格排序
├── tracking.py              # 二维初始化、连续编号跟踪与局部找回
├── surface.py               # 三维曲面拟合与姿态对齐
├── _surface_candidates.py   # 候选求解与初始化进程池
├── _surface_objective.py    # 帧内残差与解析 Jacobian
├── _surface_objective.c     # 可选的 float64 Jacobian 内核
├── display.py               # 标记叠加、曲面渲染、OBJ 导出
├── data/
│   ├── camera_params.npz    # camera_matrix、dist_coeffs
│   ├── template_points.csv  # id,x_mm,y_mm
└── README.md
```

运行时创建 `output/`，仅在需要录像时创建 `marker_detection/`；不创建检查 PNG 目录。交付包不包含虚拟环境、本机 `.runtime`、编辑器配置、缓存和完整实验输出。原始照片、标定、模板及视频示例包含在包内，解压后可按上述步骤复现。

主仓库的 `get-surface` 会导入本模块的
`SurfaceReconstructionProvider`。provider 接收 `H×W×3 float32` 线性 RGB，对当前帧执行相同的标记检测与曲面拟合，
再按 `config.yaml` 中的三套尺寸，用冻结参考弧长图反解原生参数并采样 XYZ、图像 UV、原生材料坐标和 st。
黑框内部真实轮廓提供完整胶皮 mask，包含 marker 位置。
`process(frame, fit=False)` 与 `fit_observations` 分离跟踪和拟合，图片标定从同一参考图恢复 ID，
使用全量有效 PVC marker 拟合整体曲面。`draw_contact_area` 和 `optical_anno` 从当前图检测十字，用参考网格的空间排列恢复编号。`reset` 默认保留参考坐标图；`get-surface --coordinate-reference`
可复用标定坐标图。命令、缓存与标注操作详见 [主链说明](../../docs/structure.md)。

## 4. 算法流程

1. **建立二维编号。** 检测十字中心，对完整网格做拓扑检查和排序；采用平滑图像映射检查少量多余候选点，初始化不假设纸片平整。
2. **持续跟踪。** 使用前后向光流与一对一检测匹配维持编号。搜索区域随纸片移动；局部找回必须匹配到真实检测中心，不把预测位置当作观测。
3. **表示三维曲面。** 使用双三次参数曲面 `Q(x,y)`，16 个三维系数共 48 个标量同时描述位置、姿态与平滑变形，不限定单一弯曲轴。
4. **联合优化。** 用鲁棒非线性最小二乘拟合图像投影，并约束 `|∂Q/∂x|≈1`、`|∂Q/∂y|≈1`、`∂Q/∂x·∂Q/∂y≈0`，限制局部拉伸和剪切。另有弱高阶系数正则项以抑制无观测支持的起伏。
5. **初始化与跟踪。** 初次拟合或跟踪重置时，从一个平面和六个圆柱弯曲初值出发。六个弯曲初值分别覆盖 0°、90°、45° 三个方向和正负曲率。每个初值先用 PnP 对齐，再独立求解。后续帧以刚体对齐的上一帧曲面为先验。若上一帧存在形状歧义，主解和备选解分别延续。
6. **选择与检查。** 所有候选按初值顺序收齐，统一用去除时间先验的目标打分。原有的主分支延续、歧义判定、异常观测剔除后的重算和接受阈值共同决定输出。

### 拟合如何加速

- **并行计算初值。** 在支持的 POSIX 环境中，常驻会话按需启动工作进程，每个进程使用单线程 BLAS 求解一个候选，完成后领取下一个。父进程按初值顺序评分，因此任务完成先后不影响选解。默认四个进程取自相同七候选在 2、4、7 个进程上的耗时对照。进程数受可用 CPU 和候选数限制。当前 BLAS 已启用多线程或并行环境不可用时，在调用进程按原顺序求解。
- **复用同帧计算。** 每帧只计算一次观测去畸变、置信度权重和可见点基矩阵。每个候选独立缓存最近一次残差求值使用的三维点、深度和曲面切向量。求解器在相同系数上请求解析 Jacobian（残差对 48 个系数的导数矩阵）时复用这些量。系数变化或剔除观测后重新计算。
- **直接填写导数矩阵。** 正则项、时间先验的固定导数按需构造。常驻会话可用本机 C 编译器一次构建 float64 内核，按原运算顺序填写变化的行。NumPy 提供同公式实现。单图命令采用串行七候选与同帧缓存，已有内核时直接复用，独立启动时省去创建进程池和编译的开销。

## 5. 配置与命令行

`config.json` 中的数据路径相对配置文件所在目录解析；命令行输入文件路径相对当前工作目录解析。建议在项目根目录运行。

| 配置项 | 含义 |
|---|---|
| `camera_index` | 无输入参数时使用的摄像头编号 |
| `image_size` | 标定对应的图像宽、高 |
| `camera_file` / `template_file` | 标定与物理模板路径 |
| `pixel_sigma` | 图像残差尺度，单位 px |
| `metric_sigma` | 局部等距残差尺度，无量纲 |
| `temporal_sigma_mm` | 运动对齐后的形状先验尺度，越大约束越弱 |
| `max_nfev` / `initialization_nfev` | 跟踪与初始化的求解预算 |
| `initialization_workers` | 常驻会话冷启动的并行进程上限，默认 4。设为 1 时串行求解所有候选 |
| `max_reprojection_px` | 拒绝三维估计的投影 RMS 阈值 |
| `max_metric_error` | 局部长度/正交性误差的拒绝阈值 |

主要参数：`--image` 与 `--video` 二选一，后者也支持 `capture` 保存的含 `manifest.json` 的线性帧目录；`--preview` 显示视频预览；`--no-preview` 关闭摄像头预览；`--max-frames N` 限制处理帧数；`--no-record` 仅保存数据和诊断、不保存视频；`--snapshot` 在本次结果目录保存第一帧有效重建图片后退出；`--out` 指定输出目录；`--row-direction` 指定初始行方向（auto/down/up/left/right）。完整说明可运行 `uv run python -m reconstruction.surface_reconstruction.run_reconstruction --help`。

## 6. 输出与坐标定义

图片重建结果保存到 `output/<输入名>/`：`surface.obj`、`reconstructed_points.csv`、`frame_metrics.csv`、`diagnostics.json`。检测叠图和曲面可通过预览显示，也可使用 `--snapshot` 保存 PNG。

视频结果包括 `reconstruction.avi`、`frame_points.csv`、`frame_metrics.csv` 和 `diagnostics.json`；单独的识别录像位于 `marker_detection/<同名目录>/detected_markers.avi`。默认不会覆盖已有输出，而是新建带时间后缀的目录。

| 数据字段 | 含义 |
|---|---|
| `frame`, `time_s` | 帧编号与时间；线性录像读取 manifest 中的实际时间戳，旧文件视频按帧率计算，相机使用采集计时 |
| `segment`, `id` | 连续跟踪片段与片段内编号；跨片段物理身份不保证一致 |
| `observed` | 当前是否有通过检查的实际标记观测 |
| `point_source` | `observed_fit`：观测拟合；`model_inferred`：缺点处模型推断；`unavailable`：无三维估计 |
| `u_px`, `v_px` | 图像坐标，单位 px，未观测时留空 |
| `X_mm`, `Y_mm`, `Z_mm` | 相机坐标，X 向图像右、Y 向图像下、Z 向相机前方 |
| `X_local_mm`, `Y_local_mm`, `Z_local_mm` | 去除最佳拟合整体平移与旋转后的形状坐标 |
| `confidence` | 跟踪启发式分数，不是三维精度概率 |

local 坐标原点为当前点云中心，X/Y 对齐物理模板，+Z 由 X×Y 决定。**local Z 不是相对固定平面的绝对位移，也不是相对初始帧的形变量。** OBJ 使用相机坐标，单位 mm；显示曲面和点间网格均属于插值结果。

`estimated` 表示通过当前一致性检查；`ambiguous` 表示存在相近代价的不同形状；`budget_limited` 表示达到求解预算但残差尚满足阈值。`waiting_for_grid`、`insufficient_observations`、`fit_rejected` 分别表示等待初始化、观测不足、拟合拒绝。失败帧三维坐标留空，界面不重复显示旧曲面。

相机采用“只取最新帧”，处理不及时会丢弃旧帧。录像按输入帧率编码已处理帧，发生丢帧时播放时长会缩短；分析实验时间应使用 CSV 中的时间戳，不能只依据输出录像时长。

## 7. 已知限制与常见问题

- **方向或编号歧义：** 相同十字存在 180° 身份对称性，重新初始化后不能保证相同 ID 是同一物理标记。需要跨片段身份一致时，应增加不对称或编码标记。
- **反光、模糊和遮挡：** 可能漏点或误匹配。检查识别叠加图；初始化时应展示完整网格，避免高光覆盖十字。极端透视、强折叠或重叠可能无法排序。
- **模型范围：** 单个双三次曲面不能精确表达尖锐折痕、复杂褶皱或强自遮挡。被遮挡点的模型推断不能当作测量值。
- **精度解释：** 小投影误差和小度量误差不等于小三维误差；候选搜索也不保证找到全部歧义解。实物绝对精度、动态延迟和极限形变范围尚未完成受控验证。
- **打不开相机：** 检查占用情况，尝试 `--video 1`，确认设备可输出 640×480。
- **依赖或启动失败：** 按安装步骤创建 Python 3.13 环境；不要把另一台电脑的虚拟环境或 `.runtime` 当作可移植安装包。

## 9. 方法参考

- Perriollat 等（2008），*Monocular Template-based Reconstruction of Inextensible Surfaces*：项目初始问题与不可伸展模板重建参考。
- [Bartoli 与 Collins（CVPR 2013）](https://www.cv-foundation.org/openaccess/content_cvpr_2013/papers/Bartoli_Template-Based_Isometric_Deformable_2013_CVPR_paper.pdf)：差分等距约束与模板重建。
- [SciPy least_squares 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)：鲁棒非线性最小二乘求解。
