# 故障排查

## SPEC/链接/所有权校验失败

- 症状：`python -B code/verify_specs.py` 报 YAML/一行字段/章节顺序/120 行/owns 路径/父子双向链接/本地链接错误。
- 处理：确保 SPEC 只有四个 YAML 字段（`id,parent,status,owns`）、单一根 `azimuth` 在根 `SPEC.md`、五个章节及顺序固定、`owns` 仅指向实际存在路径、父子 SPEC 互相有相对链接；根/架构/研究 README 的本地链接都必须在仓库可见（tracked 或未忽略未跟踪）文件中。工具见 `code/verify_specs.py`。

## 架构守卫失败

- 症状：`python -B scripts/check_architecture.py` 报依赖环、禁止依赖、文档锚点、硬编码绝对路径、403 outputs Python 路径/blob/内容变化、例外基线损坏或历史例外改动。
- 处理：查看 JSON 输出具体 failure；不得通过全局忽略 `outputs`、删基线条目或放宽检查“通过”。要修改受保护历史文件/迁移 403 输出源码，须获单独授权、完成回归并同步更新 `configs/architecture/legacy_baseline.json` 与守卫预期哈希；新正式源码不得引用 outputs/training、历史实验、training 或评分模块。
- 文档链接错误：修正相对路径/锚点，避免本机绝对盘符路径、用户主目录路径或跨工作树路径进入文档；历史链接若目标为本地忽略产物，应保留路径文本而非死链接。

## 缺少本地资产（常见于新工作树/新机器）

- 症状：`unified_v1 --verify-only` 报 `manifest verification failed`；expanded/Refiner/测试因缺失 `model/smplx/SMPLX_NEUTRAL.npz`、第三方 ONNX（`yolox_l.onnx`、`dw-ll_ucoco_384.onnx`）、历史权重/选择 JSON 而失败。
- 处理：从本地授权资产库按 [资产准备指南](asset_preparation.md) 放到显式位置并校验 SHA-256；不复制其他工作树全部运行产物，不伪造成功。记录缺失文件、受影响范围与重试命令到本轮审计；R2 历史工作树缺失清单见本地审计 `runtime_dependency_closure.json`，当前状态见 [当前状态](../overview/current_status.md)。
- 只读许可资产可复用现有本机只读资源时，通过明确配置/隔离测试环境完成；不得写入原许可资产或修改其他工作树。

## Python/Encoding/CRLF 差异

- 使用 `python -B` 并显式指定 UTF-8 输出（如 `-X utf8` 或设置 `PYTHONUTF8=1`）避免 Windows 控制台编码问题。
- Git 行尾：仓库 `core.autocrlf=true` 时工作树可能为 CRLF 或混合行尾（R1 的 `research/furniture_placement/__main__.py`、`evaluate.py` 为混合行尾）。比较 Git blob 身份与工作树原始字节哈希时先归一化 LF；不要将行尾差异误判为算法变化；恢复快照时规范 LF 内容可由 patch 校验，位精确字节以快照 `files/` 为准。
- `python` 命令不在 PATH：使用显式 Azimuth 解释器（本机可用 `AZIMUTH_PYTHON` 指定）；不要依赖系统商店快捷方式。

## Blender/视频/外部检测器问题

- Blender 不在 PATH：显式设置 `AZIMUTH_BLENDER` 或在脚本参数中给出路径；用 `-b --factory-startup --python-exit-code 1` 等既有 CLI 参数；Blender 异常退出先看日志再决定重跑，不修改正式产物。
- 外部检测器/空镜/视频需要显式元数据（帧时钟、相机、原始哈希）；真实生成视频/外部 AI 图未放行，不具备结果时记录缺失而不是补造；统一适配接口尚未迁移（R5）。

## 历史 R1 工作树与 R2 工作树差异

- R1 修复工作树（`fix/placement-self-intersection`）仍有 32 个未提交文件且保持原状；不要在 R2 工作树假设存在 R1 修复代码/238 项测试。R1 证据与快照位于 R1 工作树与本轮本地审计目录；需要复核 R1 时在原审计环境只读操作。
- R2 历史工作树（基于 `main@fd32eb4...`）阶段记录：其测试/回归结果不等同 R1 工作树结果；未执行项记录在 `test_results.json`、`verification.json` 与 `report.md`；当前工作树状态见 [当前状态](../overview/current_status.md)。
