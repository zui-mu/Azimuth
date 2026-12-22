# 课程运行架构与验收边界

## 真实运行依赖闭包

入口 `python -B main.py --case <fresh_rest|fresh_lap|test_high>` 的真实运行链：

1. `azimuth.core.assets`：显式资产根、文件大小与 SHA-256 校验、统一模型与模板定位。
2. `azimuth.prediction.unified.frontend` 与 `_core.dwpose`：YOLOX + DWPose ONNX 视觉前端。
3. `_core.triangulation`、`keypoint_observation`、`frontend_quality`、`local_calibration`：多视角观测、三角化、视觉证据与 `local.pt` 初始线索修正。
4. `runtime.UnifiedV1`：`regress900.pt` 初始姿态与 `gate_240.pt` 接触意图分类、`decoder_30.pt` 腕部/扶手目标解码、SMPL-X 前向与蒙皮。
5. `azimuth.solver.refiner`：Geometry Refiner v2 下半身与上半身约束搜索、逆运动学、碰撞/接触/自交检查、候选排序与回退。
6. `azimuth.core.collision`、`azimuth.core.geometry`：实际消费的 `TRIANGLE_TOLERANCE_M`、`assess_mesh`、`triangle_box_hits` 与 `box_signed_distance`。

仅用于训练、诊断、评分或历史复现的原研究文件不进入运行导入闭包。`_core/pose_train.py` 与 `_core/measure_thigh_contact.py` 虽命名含训练/研究词，但因被推理模块导入而保留，删除会破坏运行。

## 保留项与未修改项

- 模型结构、权重、特征顺序、图像预处理、归一化、相机/人体坐标约定、IK 算法、搜索范围与候选顺序、物理阈值、候选排序与回退规则保持不变。
- `code/azimuth/collision.py` 在课程路线基线 `7dfe1a3` 与当前主线 `d9ce903` 之间只删除了未被引用的辅助函数；实际消费函数实现一致。课程版仅提取被消费的函数。
- 原研究冻结 `research/unified_v1/manifest.json` 与 Refiner v2 源码未修改。

## 等价验收

以封存的 `course-route-20261222` 三例真实回放为旧版对照，同时核对其原始归档来源：

- 3/3 例真实原图运行；
- 11 数组 × 3 例逐字节一致（33/33），检查字段全集、shape、dtype、有限性与字节；
- 5 决策字段 × 3 例一致（15/15）：`mode`、`chosen`、`frozen_hand_route`、`applied_route`、`motion`；
- 4 份模型与 2 个 ONNX、SMPL-X 模板哈希不变；
- 参数更新 0 次；历史评分仅在预测等价后关联，保持原协议 1/3。

## 资产访问

课程源码通过 `configs/assets_manifest.json` 的逻辑 ID 读取资产；不按文件名、mtime 或目录搜索挑选权重。支持开发模式与独立课程模式，二者共用同一逻辑 ID 与内容哈希；`configs/unified_manifest.json` 记录课程运行源码与资产清单的 LF 字节身份，不冒充原始冻结包清单。

## 五个业务模块与调用关系

1. **视觉感知**：`Frontend` 真实读取三张标定 RGB → YOLOX ONNX 检测 → DWPose ONNX 关键点 → 三角化/视觉证据融合 → `local.pt` 修正几何证据。输出 observations、fused evidence、local calibration。
2. **自训练模型预测**：`UnifiedV1` 调用 `regress900.pt` 得到 v1 初始姿态与手状态 logits；`gate_240.pt` 输出接触路线；仅当家具含双扶手且路线非 free/free 时调用 `decoder_30.pt` 更新 active 手臂关节；其他 49 关节保持冻结。
3. **约束搜索与 IK**：`GeometryRefiner` 使用 v1 预测、视觉证据、家具与路线执行下半身/上半身搜索、IK、碰撞/接触/动作保护与候选排序；若需要，v1 arm resolve 分支再次调用共享 decoder。选择结果或回退 v1 均记录在 decision。
4. **几何检测与候选评价**：`physical_metrics` 计算座面/脚部间隙、碰撞三角面、闭合包容、采样穿深与地面穿入；`geometry_checks` 记录精修网格的 guard 谓词，不宣称完整静力/自交认证。
5. **结果输出与展示**：`export.py` 写 11 数组和四个核心文件；`visualization.py` 用真实原图/真实检测点/同一注册相机投影 v1 与精修骨架及轻量网格轮廓；`report.py` 生成离线中文 HTML，严格分层当前测量、历史等价、独立评分与未评估项。

模块契约与单位见 `src/azimuth/contracts.py` 的 `STAGE_CONTRACTS`。

