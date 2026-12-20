# `cli` 目标模块

> 状态：R3-C / Asset-2A / Asset-2B（模块 SPEC：[SPEC.md](SPEC.md)）。R3-C 增加显式 `--asset-manifest` 透传（旧 13 项或 compact 10 项清单，由 `RuntimeAssets` 做身份校验）；入口语义、线程 4/1、输出/退出码及 legacy 包装保持不变；新增安全回放入口 `scripts/run_expanded_r3c.py`。Asset-2A/2B 增加 `--asset-registry` 模式（可选 `--asset-registry-sha256`、`--source-root`、`--asset-lock`、`--run-id`，要求显式绝对 `--project-root`、禁止与 `--asset-manifest` 混用，相对目标按项目根解释），经 `run_expanded` 在推理前只校验必要依赖与实际源码根、实际使用统一 `AssetResolver` 与组合资产并写运行资产锁定记录；旧参数路径与 stdout/exit 不变；Asset-3.1 支持省略 `--asset-manifest` 时的默认包内清单兼容并修正实际路径来源记录。历史 R3-B 已提供独立研究迁移入口 `cli/expanded.py`（`python -B -m azimuth.cli.expanded`，参数 --case/--destination/--asset-root/--project-root，保持原输出新目录检查、4/1 线程、stdout 有效结果与退出码 0/2 语义）；legacy/expanded/predict.py 为薄包装；未来统一 `azimuth generate/...` CLI 仍未实现。

## 职责

统一命令行入口：参数解析、配置加载与校验、公开命令分派、退出码和用户可见日志；调用 pipeline/公开接口。

## 不负责

不实现算法、不解析资产内部字段逻辑、不定义阈值、不做实验/训练调度、不直接访问历史 outputs/training 源码。

## 数据定义与契约

未来命令形式（azimuth generate/reconstruct 等）尚未实现，仅为规划；现有正式 CLI 仍为 python -m azimuth 与各研究研究入口，须在文档中分开列出。

## 输入与输出

- 输入：命令行参数、配置文件路径、用户显式输入/输出路径。
- 输出：标准退出码、结构化日志、帮助/版本信息、调用 pipeline 的结果摘要。

## 依赖边界

- 允许依赖：pipeline、各公开模块的公共接口、配置模块。
- 禁止依赖：training、experiments、历史 outputs、评分标签；不得导入具体算法私有实现。

## 现有来源与迁移

- 当前来源：code/azimuth/__main__.py（旧重建 CLI）；research/unified_v1/__main__.py、research/geometry_refiner/__main__.py、research/furniture_placement/__main__.py（研究入口）；未来统一 azimuth CLI 尚未实现。
- 迁移阶段：R5 建立统一 CLI 与配置；现有 CLI 保留兼容包装；未来命令在实现前保持未实现声明。

## 晋升前回归要求

参数校验/错误码/新目录拒绝覆盖测试；旧入口兼容；默认入口切换需单独授权。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)，全量所有权表见 `outputs/local_audit/architecture-r2-20261216T030536Z/module_ownership.csv`（本地审计）。总架构索引见 [模块地图](../../../docs/architecture/module_map.md)。
