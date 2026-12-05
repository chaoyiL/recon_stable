# 胶皮光场匹配

从仓库根目录运行。光场对比和优化默认使用 `assets/reference_flat.npz`，相机参数和灯珠布局读自 `config.yaml`。实拍用相机 2、640×480 YUYV、手动曝光 20、白平衡 6500 K、背光补偿 0，灯带接 `/dev/ttyACM0`。

## 实拍结果

当前胶皮投影约 376×148 px，平面参考约 378×152 px。48 个标记的配准 RMS 为 0.70 px。以切换目标前的灯光为起点，通过 ACM0 逐灯调整 26 颗灯珠，再重放预设并独立采图。

| 对照图 | 优化前光场 RMSE | 重放后光场 RMSE | 降幅 |
| --- | ---: | ---: | ---: |
| `assets/reference_flat.npz` | 0.05029 | 0.04701 | 6.5% |

重放后 RGB 的全区均值偏差均小于 0.005。剩余差异主要是上半部红光偏弱、下半部偏强。本次验证覆盖当前构型下的无接触胶皮。 [数值报告](assets/acquisitions/legacy/flat_final/report.json)

## 采集、比较和调光

在胶皮无接触、位置固定时采集画面。采集启动时加载 `config.yaml` 中的默认 6.25 mm 预设。`--lightfield lightfield1` 和 `--lightfield lightfield2` 可采历史预设，`--keep-lightfield` 用于记录手动调好的当前灯光。这里的 `before` 是新建的采集目录。

```bash
uv run python -m optical_optimize capture --output optical_optimize/assets/acquisitions/before
uv run python -m optical_optimize compare optical_optimize/assets/acquisitions/before/current.npz
```

`compare` 默认把数值报告打印到终端。用 `--output` 保存报告，再加 `--preview` 可同时导出一张对照图。`capture --preview` 可附带原图 PNG。

重新匹配时，程序先拍下当前状态，再从配置中的默认光场开始逐灯测量。可用 `--start-preset` 选择预设名称或文件，或用 `--reference` 指定另一张历史参考。优化结束后，胶皮保持实拍评分最低的灯光。

```bash
uv run python -m optical_optimize optimize --port /dev/ttyACM0
```

`apply` 省略预设名称时应用默认的 6.25 mm 光场。历史平面参考预设对应 `lightfield2`。

```bash
uv run python -m optical_optimize apply
uv run python -m optical_optimize apply lightfield2
```

`apply` 使用预设记录的灯珠布局，并将 RGB PWM 字节原样发送。三套预设的四边数量均为上、右、下、左各 9、4、9、4 颗。默认和 `lightfield1` 开头空出 1 颗，`lightfield2` 空出 3 颗。

从本次预设继续细调时，使用实拍采用的 PWM 上限和探测步长。

```bash
uv run python -m optical_optimize optimize --start-preset lightfield2 \
  --max-pwm 140 --probe-step 24
```

上一轮以 `assets/reference.npz` 为目标的预设已收入历史实拍归档。 [历史预设](assets/acquisitions/legacy/reference_20261123/preset.json)

## 比较和优化方法

1. 用胶皮的 48 个十字标记把相机画面变换到参考图坐标。比较区域取两图黑框内部的交集，避开黑框边缘和十字。报告记录对齐误差与区域覆盖率。
2. 在有效区按 12 行 × 28 列统计格内均值，以线性 RGB 的格均值 RMSE 为调光目标，同时记录逐像素误差、分区有符号偏差和接近饱和的比例。
3. 逐次改变一颗灯珠的一个 PWM 通道，实拍估计光场响应。每组测量前后用同一灯光补拍，补偿采集过程中的慢漂移。
4. 用带上下界的正则化最小二乘求 PWM 更新。每个候选都用相机实拍，保留误差下降的设置，并重新发送和采集最终设置。最终报告记录优化前后胶皮十字的位移。

单独采集的实拍数据默认写入 `optical_optimize/assets/acquisitions/`，优化和坡度评分写入 `optical_optimize/runs/`。调光输出保存 `before.npz`、`start.npz`、`after.npz`、逐通道实测响应 `response.npz`、数值报告和预设。用 `optimize --preview` 额外保存一张对照图。图像 NPZ 使用仓库统一的线性 RGB 格式。离线比较多张图时沿用第一张观测图求得的变换，适用于同一拍摄位置和胶皮构型。

## 无压入坡度评分

用 `slope_capture` 采集逐通道对称扰动和单帧噪声，用 `slope_compare` 计算坡度导数与面积加权 Fisher 信息。默认名义灯距为 6.25 mm。评分默认保存报告和 `slope_optimize` 所需的数值数组。加 `--preview` 才导出信息图，加 `--geometry` 可把参考曲面缓存保留在指定目录。`slope_optimize` 用实测响应提出等 PWM 总量候选，并按复核评分选取预设。复现命令与真机结果见 [坡度微扰实验](坡度微扰实验.md)。

应用 2026-11-24 真机确认的 6.25 mm 版本。

```bash
uv run python -m optical_optimize apply optical_optimize/slope_625mm_20261124_preset.json
```
