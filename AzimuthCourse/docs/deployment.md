源码包提供 fresh_rest、fresh_lap、test_high、improve 和 failure。switch 原始图像元数据带历史路径，仅保留在本机演示版。improve 同样展示分支切换。

# Course-11 独立部署

解压到可写目录，保留 configs/standalone.flag。使用 Python 3.12 安装 python -m pip install -r requirements.txt。完整本机布局已含本机授权文件，不得转发。仅源码部署请将有权使用的文件按 configs/assets_manifest.json 的 course_path 与 configs/deployment.json 的 location 放置。模型必须匹配指定发行摘要。缺少原始训练文件时不能仅凭公开源码运行 P3。

在本地已有授权项目原件时，可在解压目录运行 python -B tools/prepare_assets.py --source-root ROOT --execute 和 python -B tools/install_profiles.py ROOT --execute。省略 --execute 先预览。ROOT 是含原件的授权源。没有该目录时按清单手工准备。分别运行 main.py --verify-profile P3、A、D300。缺失、摘要不符或错误版本应停止安装，勿替换清单摘要。第三方 ONNX、SMPL-X 和绑定人物须自行取得许可。Blender 5.2.3 可选，用 --blender-path 指定程序。

自定义目录参考 examples/cases/fresh_rest，三张 PNG 在 images 下，cameras.json 依序给出三个唯一 id、image、宽高、K、R、t 与畸变信息，registration.json 声明家具和世界变换。家具目录参考 examples/furniture/armchair_high，须提供描述与相邻 OBJ。单位米。已安装附加公开案例可用 demo.py --case improve、switch、failure。仅依据独立评分收据解释严格成功。以下保留开发模式资料。

# 部署、资产与首次运行

## 1. 依赖

`requirements.txt` 逐行声明直接依赖，使用 LF 且无 BOM：

```text
torch>=2.5
numpy>=2.0
opencv-contrib-python>=4.10
Pillow>=10
```

本轮使用 Python 3.12 Azimuth 环境，实际安装为 torch 2.15.0+cpu、numpy 2.3.5、opencv-contrib-python 5.0.0.93、Pillow 13.0.0。已使用 `packaging.requirements.Requirement` 逐项解析并核对现有环境版本满足声明；未新建全新环境安装，未升级/卸载现有环境。

## 2. 源码身份与换行

- 课程专用 `.gitattributes` 将课程文本统一为 LF，PNG/NPZ/ONNX/PT 保持二进制。
- `configs/unified_manifest.json` 记录课程运行源码与 `configs/assets_manifest.json` 的 LF 字节身份（64 项）。
- 生成与验证分离：`scripts/regenerate_course_manifest.py` 只在显式生成清单时使用；运行期 `manifest.verify_manifest()` 只读取并核验，不会在失败后自动信任或重写清单。
- 原研究 `research/unified_v1/manifest.json` 保持不变。

## 3. 两项资产模式

`configs/assets_manifest.json` 的每个逻辑资产同时拥有：

- `path`：开发模式项目权威路径；
- `course_path`：独立课程模式相对路径（`assets/models|detectors|human|metadata/...`）；
- bytes、sha256、purpose、source、license、distribution_status。

解析规则：

| 模式 | 资产根 | 路径字段 | 缺失行为 |
|---|---|---|---|
| development（默认） | 物理项目根（或 `--asset-root` / `AZIMUTH_COURSE_ASSET_ROOT`） | `path` | 报错指出逻辑 ID 与期望路径 |
| standalone | `AzimuthCourse/`（或显式 `--asset-root` 根） | `course_path` | 报错指出应放在 `AzimuthCourse/assets/...`，不回退开发路径 |

`unified_asset_files()` 返回各逻辑文件独立路径，不再强制 Unified 文件必须位于同一目录；`DWPose`、`Frontend` 与前端资产校验均按逻辑文件路径工作。

本轮验证：

- 开发模式真实资产 `--verify-only` 与三例真实运行；
- 独立模式缺失资产负控（明确报错且无回退）；
- 小型合成资产受控测试：同一逻辑 ID/SHA、两种布局解析、跨目录 unified 文件、准备工具复制与缺失拒绝。

**Course-7.1 验证结果**：独立模式完整资产复制与端到端运行仍未执行（不复制大型许可模板/ONNX/权重）；新审计目录中的最小隔离运行使用仅复制课程源码/配置与显式只读项目资产根，验证了 `--verify-only`、四模型加载、`obstacle_v5` 推理、缺失资产/身份错误拒绝、无历史审计 Python 导入及 CLI/独立脚本同模块调用。许可资产仍受本机许可约束，不能称为完全免配置、可任意分发。
- 资产清单中 `furniture.armchair_high_mesh` 使用 `development_base=course` 的课程本地 OBJ，不再指向历史 `outputs/`；正式推理不读取历史 outputs、历史工作树或历史审计脚本。

## 4. 首次运行与结果边界

- 测试临时目录使用 `AzimuthCourse/` 内临时目录，不依赖预先存在的 `results/`。
- `validate_output_path` 在昂贵模型执行前验证：必须位于项目物理根内、不能是符号链接、不能写入 `outputs/training` / `outputs/archive`、不能写入已封存历史审计、不能写入课程源码目录、目标已存在则拒绝。
- 输出目录独占创建（`exist_ok=False`）；`--demo-all` 根目录与每例子目录独占创建。
- 某例失败时保留该例 `failure.json`/`run.json`/`metrics.json` 和失败原因，分母保留，其余案例继续。

## 5. 线程与配置

- `configure_torch_runtime` 每进程只设置一次 `torch.set_num_interop_threads(1)`，避免同一进程连续运行多例时重复设置异常；每次设置 `torch.set_num_threads`，默认 4/1 与历史一致。
- `--config` 仅接受 `torch_threads`、`torch_interop_threads` 两个实际生效字段；未知字段明确拒绝，不把未实现字段伪装成已生效配置。
- 训练 YAML 通过 `training/config.py` 实际读取；各入口报告 `consumed_fields` 与 `metadata_only_fields`，未知字段拒绝。

## 6. 离线演示

`python -B main.py --demo-all` 生成 `summary.json`、`report.html` 和每例 `visualization/`。报告为离线单文件 HTML，图片用相对路径，无 CDN/联网/绝对开发路径；浏览器打开验收记录见对应审计目录。

四类评价严格分开：`current_measured`（当前网格测量）、`historical_equivalent`（仅在输出与封存预测等价并核对身份后关联）、`independent_score`（尚未执行，标 `NOT_EVALUATED`）、`NOT_EVALUATED`（缺失证据）。当前三例计算完成率 3/3、三例历史联合 1/3、Contact Gate 开发分类 47/48、历史基础留出 28/36 属于不同口径，不合并。
