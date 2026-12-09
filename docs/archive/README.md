# 历史文档归档

本目录保存已退出当前运行链路的文档，仅用于追溯：

- `cali_norm_plan.md`：已删除的 `calibrate-norm` 图片配对标定链路。
- `mlp_lut_research.md`：已删除的 table / mlp3 / mlp5 / mlp6 方法调研。
- `LUT质量评估方法与复现交接.md`：离散 table LUT 的质量评估流程。
- `新方法说明.md`：旧版逐帧光度对齐、前向模型和外部 `tools/` 路径。
- 三球固定 7 mm 厚度扫描保存在 Git 历史的 `experiments/indentation_analysis/thickness_sweep.py` 和 `thickness_reconstruction.py`。现行球面分析读取 `recon` 生成的点云。

当前运行时只支持 `BackgroundMLP + MLP8`，入口为 `uv run optical-train` 和 `uv run recon`。当前结构见 [../structure.md](../structure.md)，总览见 [../仓库说明.md](../仓库说明.md)。
