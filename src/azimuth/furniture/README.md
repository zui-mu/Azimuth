# `furniture` 目标模块

> 历史状态：R3-C（模块 SPEC：[SPEC.md](SPEC.md)）。R3-C 未改椅子 JSON 解析与家具系语义；compact 清单将家具资产映射为 `furniture.chair`（字节同源）。历史 R3-B 已抽取 `furniture/chair.py::load_chair`（原椅子 JSON 读取语义）；本阶段保留历史碰撞代理/座面/地面字段，不替换为 R1 有限面判定。

## 职责

家具唯一 ID、米制 CAD 原始网格/渲染网格/碰撞代理分离、家具系原点/尺度/朝向/地面、有限交互表面定义（surface ID、法向、切向边界、原 CAD 面索引、净空/可达性查询）；家具几何合法性检查。

## 不负责

不定义具体交互意图、接触类别或承重语义（interaction），不生成姿态候选（generation/refinement），不做最终验收（verification），不读图像或参考姿态。

## 数据定义与契约

家具坐标系、原始网格/渲染网格/碰撞代理、有限表面与原 CAD 面索引由 docs/contracts/furniture.md 定义；资产身份与版本由 docs/contracts/experiment.md 约束。

## 输入与输出

- 输入：家具资产包（原始 CAD、asset.json、区域/表面定义、碰撞代理）与版本/哈希；查询点或目标区域。
- 输出：表面几何、法向间隙、切向投影、最近点、有限表面查询结果；资产校验结果。

## 依赖边界

- 允许依赖：core。
- 禁止依赖：human、perception、reconstruction、interaction、refinement、generation、training、experiments、outputs、scoring；允许读取自身资产文件契约。

## 现有来源与迁移

- 当前来源：model/chair.json、model/chair.obj、model/SPEC.md；code/azimuth/geometry.py 的盒体；research/furniture_placement/assets.py、finite.py、signature.py（R1 候选）；research/unified_v1/cad_contract.py；geometry_refiner 有限座面/扶手逻辑。
- 迁移阶段：R4-C 通过 Asset-3.2 注册表接入有限面与碰撞代理；R1 有限面逻辑在等价验证后晋升。

## 晋升前回归要求

有限面法向/边界/原面索引夹具；资产合法性与哈希拒绝；与旧 chair.json/placement 区域定义逐例距离等价。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)，全量所有权表见 `outputs/local_audit/architecture-r2-20261216T030536Z/module_ownership.csv`（本地审计）。总架构索引见 [模块地图](../../../docs/architecture/module_map.md)。

## R4-C 家具边界

由 pipeline 从 adapters.assets 获取已授权、经内容验证的成员，将身份与路径传入 furniture。家具层仅依赖 core 与基础库，提供家具系米制几何，不裁决交互、静力或物理通过。expanded 在人体初始化前校验硬椅，保留原碰撞盒和座面算法。

通过 pipeline.expanded_inference.registered_furniture(resolver, role) 加载完整几何。geometry.Furniture.query(name, xyz) 接收 XYZ 或 N×3，返回 Hit 或元组。详见 [家具契约](../../../docs/contracts/furniture.md)。
