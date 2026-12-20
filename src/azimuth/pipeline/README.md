# `pipeline` 目标模块

> 状态：R3-C / R4-B.5 / R4-B.6.1 / Asset-2A / Asset-2B（模块 SPEC：[SPEC.md](SPEC.md)）。Asset-2A/2B：`run_expanded` 增加统一资产注册模式（`asset_registry`、显式受信任根与可选注册表摘要钉住），正式推理前只校验必要角色与组合资产（`character.smplx_neutral`、`furniture.legacy_hard_chair`），实际经 `adapters.assets.AssetResolver` 消费中性模板/furniture 合约/encoder/expanded 与 selection/decision/training 元数据；`run_lock.py` schema 2 写 `run_assets.lock.json` 记录声明状态、实际校验项、实际消费资产/角色/逻辑 ID/版本/SHA-256/路径、组合访问、输入、源码与 Git 身份、成功/失败/缺失项；目标/锁路径统一项目内绝对目标、源码根核对，失败锁不覆盖成功且不静默异常。旧 legacy-13/compact-10 路径及输出/stdout/exit 不变；Asset-3.1 修复 manifest 省略时默认清单兼容与历史默认入口路径恢复，并记录实际路径/访问来源。CP0076 Multi-HMR 迁回与 Asset-3 清理按前序审计记录；本轮不再扩大删除。R4-B.6.1：`run_expanded` 一次加载 `CalibratedViewSet`、经 `validate_expanded_camera_view_set` 验证后沿 `predict_case`/`encode_tokens`/`frames`/`observations` 复用；`predict_case` 的 `case_bundle` 只接受 loader 签发 `CalibratedViewSet`（拒绝裸 tuple/list、伪造/旧新/跨案例混用），`encode_tokens` 直接调用亦同；expanded 集合错误在张量化/裁剪/locator/decode/refine/export 前拒绝，合法八例最终/中间阶段精确等价。R4-B.5：`run_expanded` 在资产/模型构建前用 `load_case_camera_bundle` 验证案例与图片输入并复用不可变内容绑定；`predict_case` 未提供绑定或绑定不匹配时仍 fail-closed，非法输入不产生图片读取（非法路径）或 pose/mesh/checks 输出；合法八例最终/中间阶段保持精确等价。`build_refiner` 不再预加载被覆盖的 geometry；`_runtime` 不再加载丢弃的 upper locator/stage4；`load_model` 仅接受已核验 frozen `expanded` 选择并通过严格 loader 直接构造网络；每 run `torch.load` 从 7 降至 3（expanded/upper_encoder/lower_encoder），FullBodyNet 构造 1/forward 1，UpperBodyNet 构造 2/forward 2，ArmPoseFusion 0/0；旧 13 项与 compact 10 项共用同一逻辑。历史 R3-B 已抽取 expanded 编排：`expanded_selection.py`（outcome/decision 哈希绑定、geometry/expanded 模型选择/加载）、`expanded_inference.py`（按原顺序构造/加载、`encode_tokens`、`predict_case`、`run_expanded`，经显式 verification 契约调用独立判决）、`output.py`（原格式 pose.npz/mesh.npz/checks.json 写出）；不整体搬入历史训练/评分 run_study 功能。

## 职责

完整流程编排：阶段顺序、状态、输入输出传递、错误处理、重试/断点恢复与进度；调用各模块公开接口，聚合结构化状态。

## 不负责

不实现算法/模型/几何/验收逻辑，不定义阈值或验收规则；不直接读取历史 outputs 或训练源码；不伪装训练/实验调度；不得自行宣布验收合格（仅引用 verification 结果）。

## 数据定义与契约

流程阶段输入输出引用各模块契约与 docs/contracts/observation.md、verification.md；运行清单与哈希见 docs/contracts/experiment.md。

## 输入与输出

- 输入：CLI/配置提供的案例、资产与模式、显式阶段选择。
- 输出：阶段状态、运行收据、预测/验收调用结果与错误。

## 依赖边界

- 允许依赖：core、camera、furniture、human、perception、reconstruction、interaction、refinement、verification、generation、adapters。
- 禁止依赖：training、experiments、历史 outputs 模块、评分标签；不得绕过公开接口直接调用私有实现。

## 现有来源与迁移

- 当前来源：outputs/training/combined_motion_study/predict.py、run_study.py 的编排部分；wholebody_eval 的流程部分；research/unified_v1/__main__ 与 geometry_refiner CLI 的入口外壳。
- 迁移阶段：R3 抽取 expanded 推理闭包到正式源码与兼容包装；R5 拆分完整 pipeline 与 experiments 调度。

## 晋升前回归要求

与 expanded 同输入输出等价；阶段失败/回退/错误码夹具；离线/无训练源码运行测试；不改变默认选择。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)，全量所有权表见 `outputs/local_audit/architecture-r2-20261216T030536Z/module_ownership.csv`（本地审计）。总架构索引见 [模块地图](../../../docs/architecture/module_map.md)。
