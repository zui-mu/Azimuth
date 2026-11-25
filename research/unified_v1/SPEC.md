---
id: azimuth/research/unified_v1
parent: azimuth/research
status: candidate
owns: [research/unified_v1]
---

# Unified v1 冻结三图推理

## 职责（Responsibility）

从同一人物的一组三张标定 RGB 和 CAD 恢复中性 SMPL-X。冻结 YOLOX-L 与 DWPose-L 提供几何观测，
三角化和 `local` 校准得到坐标线索，回归 900、240 步镜像门控和 30 步手部解码产生一次前向的可编辑结果。

## 对外公开入口（Public Surface）

- 入口为 [包导出](./__init__.py) 的 `UnifiedV1`、`verify_manifest` 和 `load_evidence_cache`。
- `UnifiedV1.predict(views, furniture, *, camera_ids=None, evidence=None)` 接收注册视图目录与家具 JSON。
- `UnifiedV1.predict_tensors(images, cameras, asset, evidence)` 支持已经验证的同组三图张量。
- `python -B -m unified_v1 --verify-only` 校验本地模型清单和许可模板，推理 CLI 用法见 [README](README.md)。
- 供研究精修复用的数值入口见 [公开导出](./__init__.py)，包括 `BodySubset`、`seat_gap`、`pack_pose`
  及旋转、成对 XY、CAD 特征和 Box SDF 辅助函数。
- `UnifiedV1.refine_arm_seed(...)` 在保持冻结读图模型的前提下，为大幅几何精修重解上肢初值。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 运行时依赖 Python、PyTorch、NumPy、Pillow、OpenCV 与 [资产清单](manifest.json)。
- `_core`、前端实现及权重构造由本包封装。跨模块几何依赖方向见 [父规范](../SPEC.md)。
- 对同一组三图可选择原图前端或匹配的线索缓存。手工标点、参考姿态和最终评分属于外部评价。
- 冻结文件变更时更新清单和逐例等价证据。许可人体模板始终作为显式外部资产。

## 数据契约与不变量（Data Contract & Invariants）

- 批次外 RGB 为 `uint8[3,3,120,160]`。相机为 `float32[3,16]`，包含 9 个旋转值、3 个平移值与 4 个归一化内参。
- 线索包括 `foot_xyz_m[4,3]`、`hand_xyz_m[2,4,3]`、`palm_normal[2,3]` 和标量 `pelvis_z_m`。
  足点依次为左跟、左前掌、右跟、右前掌；手点为腕、掌根、桡侧、尺侧，带置信度与有效掩码。
- 原生 `pose[55,3]` 和 `translation[3]` 与 `packed[69]` 同源。网格 `vertices[10475,3]`、关节
  `joints[55,3]` 和三角面使用冻结拓扑。顶点与关节以家具系米表示。
- 路由依左右手次序，`0` 搭扶手、`1` 放腿、`2` 悬空。上肢前向的根、躯干、双腿及 30 个手指关节保持冻结。

## 关键取舍与已知边界（Decisions & Known Limits）

- 资产绑定到回归 900、镜像门控 240、`decoder_30.pt`、`local` 与两份 ONNX。275 例封装回放旧结果逐例等价。
- 四份项目训练的 `.pt` 随包跟踪；第三方 ONNX 和许可模板由本机显式提供并校验哈希。
- Refiner v2 锁定已初始化对象的 `decoder` 和 `regress.backbone` 布局来复用冻结解算。改布局须复验两条入口。
- 基础留出联合 21/36、归档座面 176/176、归档联合 138/176。历史 AI 完整联合 0/3，42 个标点平均 18.19 px。
- 结构数据中的身体尺度保持基准。三张 AI 图的生成不一致、遮挡和轴向歧义会保留到最终网格。
