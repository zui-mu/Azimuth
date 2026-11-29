# 分支与工作流

## 分支模型

| 分支或标签 | 起点或封存提交 | 用途 |
| --- | --- | --- |
| `main` | `fd32eb4e20484639a27c9b8503bcc7808ff3c718` | 正式发布基线。新主线晋升须经双轨验收和单独发布授权 |
| `mainline/mv-recon-refiner` | 从 `1dd5a8df6ca749f60a11dd299db6928ed3f9a620` 切出 | 唯一活跃产品研发主线。短命 `feat/<scope>`、`fix/<scope>` 或 `eval/<scope>` 分支从此切出，小步提交并以它为回流目标 |
| `research/interaction-generation` | 收尾于 `1dd5a8d` | 冻结研究分支，保留全部开发历史 |
| `milestone/node-b-frozen` | `8cde3737e31e52082f7ab7a19116c9ba0834a6a4` | 节点 B 独立回归锚点 |
| `milestone/p1-camreg-and-p05` | `6993b48708ba0b17f3cf7cc1bb9419a8d9e75214` | P0.5 与 P1 已验收的主线快进端点 |
| `archive/task4-explorations` | `1dd5a8df6ca749f60a11dd299db6928ed3f9a620` | 含 `793561f` 的任务 4 对照及后续座椅与离线读图收尾 |
| `stage0-hardened-20261127`、`stage1-p3-frozen` | 分别解析到 `fd32eb4`、`e73e882` | 历史加固和 P3 权重配置锚点 |
| `research/contact-calibration-joint-solver` | `c530e8756546ee671d47a5b78924923dcd42b810` | P3/P4 及阶段 2 对照 |
| `research/contract-hardening-and-stability`、`wip/unreviewed-training-and-notes` | `fd32eb4`、`5260465` | 历史工程加固与未审工作备份 |
| `azimuth-milestone-specs`、`codex/armrest-interaction-training` | `8f78c7c`、`9d6c710` | 历史规范和扶手训练分支 |

节点 B、任务 4 与 P1 里程碑使用轻量标签。按团队约定视为不可移动锚点，修订用新标签。Git ref 本身可写，远端发布之外还需配置标签保护才能强制执行。发布按授权使用正常推送或对应 PR。主线文档提交与 `expanded` 的发布决定各自独立。

## Worktree 与资产

1. 开工用 `git status --short --branch`、`git worktree list --porcelain` 与 `git rev-parse HEAD` 确认 checkout 和待提交改动。已经验证完的改动按职责提交。未完工作可保存到本地 WIP 分支或带说明的 stash 并核对未跟踪文件清单。
2. 需要并行隔离时从已提交的主线基线创建短命分支/独立 worktree。记录原 checkout、基线 SHA、拥有的目录和资产来源。关联 worktree 共用对象库和 refs，各自有索引、HEAD 与忽略资产。
3. 通过 `AZIMUTH_PYTHON`、可选 `AZIMUTH_DEPS` 与具体 CLI 资产参数配置本机。测试支持 `AZIMUTH_SMPLX_PATH`、`AZIMUTH_MODEL_DIR`、`AZIMUTH_EXPANDED_GEOMETRY` 等显式路径。核对 Unified v1 目录的两份 ONNX 和许可模板 SHA-256。Refiner v2 现行 CLI 使用包的默认模板位置，按 [Unified v1 使用说明](../research/unified_v1/README.md) 同步。使用新输出路径并核对实际调用的是待验 checkout 源码。
4. `/outputs/`、`/data/`、许可模板和第三方权重受 [.gitignore](../.gitignore) 与 [Unified v1 本地规则](../research/unified_v1/.gitignore) 管理。四份已跟踪的项目 `.pt` 见 [冻结资产清单](../research/unified_v1/manifest.json)。已经被跟踪的历史 `outputs/training/` 源码和报告依照历史兼容边界保留。新增审计产物写到本地独立目录并保存可复跑收据，新提交体积上限为 50 MiB/文件。含密钥、个人标识的源数据与许可模型按工作规范仅本地管理。

## 提交前门禁

- 复核 [根规范](../SPEC.md)、所属包 SPEC、依赖方向与变更前后 diff。若合同或阈值变更，同提交记录架构或 ADR 依据。
- 仓库根目录以项目 Python 3.12 配置模块路径后执行三套测试及规范校验。冻结归档目录内的旧研究脚本按其对应锁文件与套件逐项复跑。

  ```powershell
  $root = (Get-Location).Path
  $py = $env:AZIMUTH_PYTHON
  $env:PYTHONPATH = (@("$root/code", "$root/code/tests", "$root/research", $env:AZIMUTH_DEPS) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
  & $py -B -m unittest discover -s code/tests -v
  & $py -B -m unittest discover -s research/interaction_generation/tests -v
  & $py -B -m unittest discover -s research/interaction_generation/contact_readout/tests -v
  & $py -B code/verify_specs.py
  Push-Location research
  try { & $py -B -m unified_v1 --verify-only } finally { Pop-Location }
  ```

  每个命令都应单独核对退出码和日志。从本机读取冻结开发的标定原图与 CAD 重跑 [Refiner v2 冒烟](../research/geometry_refiner/README.md)，核对 11 个 NPZ 数组、姿势保护和候选决策。Windows 换行转换可能改变跟踪源码的工作树原始哈希，需比对 Git blob 与归一化源码后才能认定为换行差异。按 [Node B 夹具说明](../research/interaction_generation/README.md) 读取旧锁和许可模板，输出到新目录，比较 22 条判定、起点数、接受姿态字节和改名等价。
- `git diff --check`、`git diff --cached --check` 和暂存区清单逐项核实。用 Git blob 计算大小、SHA-256 并扫描敏感内容。验证 `expanded` 入口以及已跟踪权重的 diff，另核对许可模板、选择文件、决策、权重与配置的本地哈希。新目录的 run 记录提交、输入、权重、分母、种子、时间与命令。
- 提交后确认当前分支、标签对象与 `git status --porcelain`，有远端授权时再执行发布操作。历史 `outputs/local_audit/`、许可模板和冻结配置仅供读取。
