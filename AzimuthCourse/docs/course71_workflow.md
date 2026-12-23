# Course-7.1 课程工作流、算法与交付边界

本页是 Course-5 至 Course-7.1 课程实现的收口说明；具体实验与审计证据保留在项目
`outputs/experiments/course71-release-review-*`，不随课程源码提交。

## 1. 项目解决的问题

从三张同姿标定 RGB 与同一公制家具 CAD 重建静态交互 SMPL-X 姿态、人体网格与可编辑
Blender 结果，并用显式几何约束搜索修整接触、座面、足底、扶手障碍与动作保护。当前
验证覆盖一把硬椅、三例真实 AI 图和 48 条合成开发输入（36 个唯一参考姿态）；不宣称
通用家具、任意体型或未登记真实场景全部适用。

## 2. 三视图输入与标定要求

- 输入目录包含三张登记 RGB PNG（默认 `01_main`、`02_aux`、`03_aux`，顺序固定）、
  `cameras.json`（固定焦距、无斜切、三台唯一 ID 相机）和 `registration.json`
  （家具锚点注册）。
- 图像与相机/CAD 身份在入口校验；三视图必须对应同一人物与同一静态动作。
- 家具描述 JSON 与 `furniture.obj` 使用家具坐标系米；CAD 地面、座面、扶手、靠背和
  碰撞盒字段必须完整。

## 3. SMPL-X 模板格式

使用中性 SMPL-X 模板（`beta=0`、表达为零、比例 1.0、原始手指轴角）和官方 10,475
顶点拓扑；许可模板不随源码提交，通过显式资产根只读访问。人体输出包含 `pose`
`float32 [55,3]`（SMPL-X 原生局部轴角，rad）、`translation float32 [3]`（原生轴序，m）、
`vertices [10475,3]` 与 `joints [55,3]`（家具坐标，m）。

## 4. 家具模型格式

家具为项目自述 JSON + OBJ；课程示例 `examples/furniture/armchair_high/` 的 OBJ 为
课程本地小资产（`assets_manifest.json` 中 `development_base=course`），不依赖历史
`outputs/` 路径。物理阈值为三角面相交容差、座面窗口、地面穿入与 CAD 碰撞检查；
具体阈值不在训练或求解策略中改写。

## 5. 四个自主训练模型职责

| 模型 | 职责 | 现有权重 |
|---|---|---|
| `local.pt` | 对三角化视觉证据做有界局部几何修正（34,027 参数 `ResidualModel`） | 冻结，未替换 |
| `regress900.pt` | Unified v1 初始姿态、手臂残差与手状态上游（`UpperPose`） | 冻结，未替换 |
| `gate_240.pt` | 每侧 `rail/thigh/free` 接触意图分类（`DistanceGate`） | 冻结，未替换 |
| `decoder_30.pt` | `ForwardRailTargets` 腕/肘目标、掌面支撑、扶手 SDF 避让 | 原始 A 权重；Course-6 B30/C30 为研究候选，未替换正式权重 |

## 6. 第三方预训练模型职责

YOLOX-L 负责人检测，DWPose-L 负责全身关键点；它们与 SMPL-X 许可模板、ONNX 文件
不提交仓库，经 `configs/assets_manifest.json` 的逻辑 ID 与 SHA-256 从显式资产根只读
加载。训练/推理均不下载模型、不调用外部 API。

## 7. 三角化、IK、约束搜索与候选排序

- 视觉前端：三视图观测与三角化 → 视觉证据融合 → `local.pt` 修正。
- Unified v1：`regress900.pt` 生成初始姿态；`gate_240.pt` 冻结接触路线；`decoder_30.pt`
  或显式候选只更新活动手臂，非手臂 49 关节与根平移冻结。
- 指尖/腕部 IK：腿部和手臂解析 IK 共享推理定义；`LegDecoder` 与 `WristTargets` 原生
  轴角与米坐标。
- 下肢 Course-5..7：双区域足底接触、座面/足底联合评估、SMALL/LARGE 动作保护；
  `stable_v4` 使用数值稳定量化排序（0.05 mm/0.1° 等价带 + 候选 ID tiebreak）；
  `seat_v5` 及诊断 `seat_recovery_v5` 增加座面反馈根高、双向膝提示、有限踝目标。
- 上肢 Course-5..7：大腿表面局部腕 IK、肘 swivel、分阶段普通/局部精查预算（每手
  最多 48 次唯一精查）、自由手保护；`obstacle_v5` 在真实家具碰撞/≤10 mm 近障碍时
  根据当前前臂/手与障碍几何计算水平接触切向逃逸方向，追加有限腕目标偏移 + swivel
  候选，精确检查后才接受。
- 候选排序只使用独立几何/动作/接触指标与确定性稳定键；任何参考姿态、参考网格、
  评分标签或历史案例标识都不进入正常求解。

## 8. 接触检测与物理检查

`GeometryRefiner` 使用实际 SMPL-X 蒙皮/网格检查座面/足底间隙、家具 CAD 三角面相交、
闭合包容、采样穿深、地面穿入、人体自交、手部接触语义与双掌区几何。`geometry_checks`
是 guard 谓词，不等同于完整静力平衡、真实承重或完整物理认证。接触语义、足够的掌心
近距离/朝向与真实物理支撑是不同概念，分别报告；不强制双掌区接触。

## 9. 默认策略与推荐实验策略

- 正式课程入口默认仍是 `legacy`，正式 `expanded` 与正式模型权重均未修改。
- Course-7.1 严格配对：A4/B4 46/48，A5（原始 A + `obstacle_v5`）47/48，B5（B30 + `obstacle_v5`）47/48；开发集布尔通过完全一致。之后已曝光历史回归显示 A5 在 `blind_plain` 为 34/36（B5 35/36），丢失一个严格成功、`hands_both` 少一个且 `forearm_torso` 多一个；B5 具有可复核收益且保留历史 35/36、11/12。因此**最终推荐 B5（B30 研究 checkpoint + `obstacle_v5`）**，课程交付显式依赖 Course-6 B30 候选；A5 仅用原始四份权重也能取得开发集 47/48，保留为备选但不作为最终推荐；二者都不自动晋升或替换权重。
- 新增预设：`seat_v5`、`obstacle_v5`、`constrained_v5`；`seat_recovery_v5` 仅为诊断，需显式启用，不自动启动或胜出。

## 10. 安装与运行命令

```powershell
python -B main.py --verify-only
python -B main.py --case fresh_rest --solver-policy obstacle_v5 --output <项目内新目录>
python -B main.py --case fresh_lap --solver-policy obstacle_v5 --output <项目内新目录>
python -B main.py --case test_high --solver-policy obstacle_v5 --output <项目内新目录>
python -B main.py --demo-all
python -B main.py --case fresh_rest --export-blender
```

使用 B30 研究候选必须显式传入经校验的 `--decoder-checkpoint <candidate.pt>`；正式
默认不自动加载候选权重。训练复现命令（不启动训练时只读检查）：

```powershell
python -B -m training.train_local --inspect
python -B -m training.train_regression --inspect
python -B -m training.train_classifier --inspect
python -B -m training.train_decoder --inspect
python -B -m training.train_decoder --prepare-data --output <目录> --dataset-cache <文件> `
  --data-root <数据根> --manifest <manifest.json>
```

训练数据路径也可用 `AZIMUTH_COURSE_DATA_ROOT`、`AZIMUTH_COURSE_TRAIN_MANIFEST`、
`AZIMUTH_COURSE_TRAIN_EVIDENCE`、`AZIMUTH_COURSE_VALIDATION_EVIDENCE` 显式提供，不依赖
固定时间戳历史目录作为唯一定位方式。历史 `course61` 诊断需要显式传入路径或
`AZIMUTH_HISTORY_*` 环境变量，不被正式推理导入。

## 11. 输出

单例结果写 `result.npz`（faces、v1/refined 各 5 数组）、`decision.json`、`run.json`、
`metrics.json`、`prediction_summary.json`、`summary.json`、`report.html` 与
`visualization/`；`--export-blender` 输出 `blender/interaction.blend`、OBJ、预览和回读
收据。运行时记录模型/输入/证据/政策身份、线程、耗时、阶段契约与未评估项。

## 12. 现有训练入口及完成程度

| 模型 | 历史真实训练证据 | 课程训练源码/入口 | 当前能力边界 |
|---|---|---|---|
| `local.pt` | 历史研究存在真实训练记录 | `training/train_local.py` | Course-8 已补齐真实 `--fit-constants/--fit`、恢复与候选 `--local-checkpoint`；12 步短跑 + 600 步正式训练完成并与历史逐张量一致；默认正式权重未替换 |
| `regress900.pt` | 历史研究存在真实训练记录 | `training/train_regression.py` | Course-8.1 已补齐真实 `--fit`、冻结下肢初始化、冻结协议、开发 guard/自动选权、恢复一致性与 `--regression-checkpoint`；12 步短跑 + 1200 步正式训练完成并与历史逐张量一致；默认正式权重未替换 |
| `gate_240.pt` | 历史研究存在真实训练记录 | `training/train_classifier.py` | 完整训练循环与 `--fit`（需显式授权环境变量），本轮未执行真实训练 |
| `decoder_30.pt` | 历史研究存在真实训练记录 | `training/train_decoder.py` | Course-6 真实 `mapping` 微调入口（12,391 参数）已有 B/C 收据；未重训原始全量 decoder，本轮未训练 |

Course-6 B30/C30 收据记录 60 个真实 `optimizer.step()` 步、mapping 参数改变、非 mapping
冻结参数未变；B30 SHA-256 `602265554a8b3706bcfa558d09ce02c793ce74d97cf77539fac8eee859edafd9`。
权重存在或 `--dry-run` 通过不表示本轮完成真实训练。

## 13. 已知限制与失败案例

- 开发集 47/48 是 `new_development` 开发集成绩；历史 `blind_plain` 35/36、
  `blind_varied` 11/12 是已曝光回归，不重新排名或调参；历史 AI 无三维真值，仅报告
  可用字段。历史回归显示 A5 在 `blind_plain` 上少一个严格成功，最终推荐 B5；
  不将开发集改善直接宣称为通用泛化。
- 开发失败 index7：严格 SMALL ±2 mm 根高下无座面/足底联合可行解；诊断恢复可修但
  逐例踝/腕/MPJPE 代价高，未自动采用。
- index17/41 为同姿不同外观；障碍感知候选帮助 index17，index41 最终收益来自普通/
  局部候选重排与选择，候选需以实际 trace 为准。
- 接触质量为 16/16 语义接触、0/16 双区域严格支撑（参考同样 0/16）；未测量真实
  压力/承重。`palm_normal` 角度与部分连续扰动（如 index28 约 12.2 mm）仍待改进。
- 训练数据 96 行实际 72 个唯一姿态，缺少显式 forearm/armrest 硬负例；复制行或重复
  外观不视为独立姿态。未新增训练数据。
- 独立运行仅解除了源码/历史审计/历史训练输出依赖；许可 SMPL-X 模板、ONNX 和四份
  权重仍需本机合法资产根，不能称为完全免配置、可任意分发。
- 开发默认 `legacy` 与正式 `expanded` 仍保留，A5/B5 为经验证的实验推荐而非自动晋级。
