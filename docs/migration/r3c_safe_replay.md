# R3-C/R3-D 安全复跑、通用安全层与历史脚本风险登记

## 历史脚本风险（只读，不得直接运行）

R3-B 审计目录内的一次性批量脚本（`run_campaign_r3b.py`、`rerun_ce_traces.py`、`prepare_new_envs.py`）将原审计目录硬编码为目标路径，并包含 `shutil.rmtree` 清理已有输出、追踪或隔离环境的逻辑。直接运行这些脚本会覆盖/删除历史证据，或把新结果写回冻结的 R3-B 审计目录。R3-C/R3-D 禁止运行上述历史脚本，禁止用原 `run.md` 的批量命令覆盖历史目录，也不修改 R2/R3-A/R3-B/R3-C 审计目录和旧报告；历史目录只作为只读基线。

## 通用安全层（R3-D 起，无阶段前缀白名单）

- `scripts/replay_safety.py`：提供拒绝/校验原语，不提供删除/覆盖/链接原语；没有 `architecture-r3c-*` 或其他阶段名前缀放行规则。只有包含 `protocol_*.json` 且尚未写入封存标记（`handoff.json`/`handoff.sha256`/`verification.json`）的**活跃未封存审计根**可承载新运行输出；R0–R3-C 及未来已封存阶段审计目录及其内部新子目录一律拒绝，未来阶段无需扩展白名单，只需先写入本阶段协议。
- 拒绝目标已存在/被复用、路径 `..` 穿越、缺失父目录、符号链接与 Windows junction（目标及全部父层）、目标与输入根/资产根/基线根/运行时源码根/输出根的危险覆盖；保护路径校验在创建任何输出目录前完成，失败不改动原文件。
- `scripts/r3c_safety.py`：保留为向后兼容转发层（`from replay_safety import ...`），既有调用/命令语义兼容；新代码直接使用 `replay_safety.py`。
- `scripts/expanded_portable_cases.py`：校验便携固定清单与输入根（8 个唯一逻辑 ID/固定顺序、相对 `cases/<id>` 路径、相机/图像哈希、禁止重复/漏例/ID 路径逃逸、禁止参考姿态/网格/答案/标签及便携案例目录额外文件），并提供 copy-only 审计输入包构建器。
- `scripts/run_expanded_r3c.py`（保持 R3-C 命令兼容，新增 R3-D 参数）：仍是单一维护复跑入口。显式分离源码根、可选归档运行时源码根、资产根、显式 manifest、固定输入清单/输入根、只读基线根与新运行根；复制新源码/资产/最小输入到全新隔离环境（copy-only，无删除/链接），支持 `--entry cli|legacy`（`legacy` 实际执行 `legacy/expanded/predict.py` 薄包装，非仅复制）与 `--trace`；推理产物先写 `sealed_outputs_receipt.json` 封存，再由独立比较器读取只读基线（`--baseline-root`），不把黄金答案带入推理环境；失败保留现场。
- `scripts/prepare_expanded_compact_assets.py`：从显式旧只读资产根 + 旧 13 项 manifest + compact 10 项 manifest 定义生成字节相同的只读紧凑资产包到全新目录（copy-only，无软/硬链接/目录连接，不复制已移除的 3 个模型，不修改旧资产/旧清单）；输出 `manifest.json`、10 项资产与 `prepare_receipt.json`。
- `scripts/compare_expanded_r3c.py`：按实际数据语义对齐中间阶段（不依赖被移除函数调用序号），只在预注册冗余初始化阶段允许 `REMOVED_BY_DESIGN`；最终必选字段缺失或空 `intermediate_exact` 直接失败。输出目录必须全新且受通用安全层保护；使用独占写入模式创建 CSV/JSON/first_difference，拒绝覆盖已有比较记录；默认固定清单为公开便携配置 `configs/architecture/expanded_portable_cases.json`，不再默认指向特定历史审计目录。

## 标准 PowerShell 命令（占位符为显式本机路径，不写入源码）

```powershell
$root = (Get-Location).Path
$python = if ($env:AZIMUTH_PYTHON) { $env:AZIMUTH_PYTHON } else { 'python' }

# 1) 构建 compact 10 项资产包到活跃未封存审计根内的全新目录（源资产根/旧清单只读）
& $python -B scripts/prepare_expanded_compact_assets.py `
  --source-asset-root <read-only-old-asset-root> `
  --source-asset-manifest <old-13-manifest.json> `
  --compact-manifest configs/architecture/expanded_runtime_compact_v1.json `
  --output-dir <new-package-root>/expanded_runtime `
  --audit-root <active-unsealed-stage-audit-root>

# 2) 一条命令安全运行固定 8 例 + 封存后严格最终等价检查（--run-root 必须不存在）
& $python -B scripts/run_expanded_r3c.py `
  --source-root $root `
  --asset-root <new-package-root>/expanded_runtime `
  --asset-manifest <new-package-root>/expanded_runtime/manifest.json `
  --fixed-cases configs/architecture/expanded_portable_cases.json `
  --input-root <portable-cases-input-root> `
  --run-root <new-run-root> `
  --baseline-root <read-only-baseline-outputs-root> `
  --audit-root <active-unsealed-stage-audit-root> `
  --entry cli

# 3) 实际执行 legacy 兼容包装 + 追踪；或旧 13 项兼容回归
& $python -B scripts/run_expanded_r3c.py ... --entry legacy --trace --group B_legacy_compact
& $python -B scripts/run_expanded_r3c.py ... --asset-root <old-asset-root> --asset-manifest configs/architecture/expanded_runtime_assets.json --group C_legacy13_compat

# 4) 语义中间比较（全新输出目录；不覆盖已有记录）
& $python -B scripts/compare_expanded_r3c.py `
  --old-group-dir <read-only-old-trace-group> --new-group-dir <new-trace-group> `
  --group C6 --fixed-cases configs/architecture/expanded_portable_cases.json `
  --output-dir <new-comparison-output-dir> --audit-root <active-unsealed-stage-audit-root>
```

## 安全拒绝语义与负例

安全入口在创建任何目录前完成校验；已存在的输出根、封存历史审计目录（含 R3-C 及任何未来完成阶段）及其内部子目录、受保护根/其祖先、路径穿越 `..`、符号链接或 Windows junction 父路径均以非零退出（`R3C_REPLAY_REJECTED`）拒绝，原文件哈希不变。R3-C 负例覆盖已存在输出根、R3-B 历史审计、路径穿越；R3-D 新增负例（独立临时夹具）覆盖活跃/封存审计区分、拒绝封存审计内新子目录、显式封存审计根拒绝、junction 父路径拒绝、已有比较输出拒绝且保留字节、重复/缺失/逃逸固定案例、便携输入额外参考文件/哈希篡改拒绝、缺失资产在创建运行根前失败。不得通过删目录、改旧报告或放宽比较来绕过拒绝。

## 资产清单与版本区分

旧 R3-A/B 13 项 manifest（`configs/architecture/expanded_runtime_assets.json` 与包内 `src/azimuth/runtime_assets.json`）字节/SHA-256 保持不变，继续显式兼容；R3-C compact 定义 `configs/architecture/expanded_runtime_compact_v1.json`（`manifest_id=azimuth.expanded.compact`、`manifest_version=R3-C-v1`，10 项逻辑 ID/相对布局）身份独立。紧凑包实际许可资产仅在本地审计目录生成，不入 Git；`RuntimeAssets` 通过显式 `--asset-manifest` 区分，不自动搜索、不按 mtime 选择、不静默回退旧目录与权重。R3-D 便携清单只保存逻辑案例身份与哈希，不依赖历史 `outputs/training` 目录结构。
