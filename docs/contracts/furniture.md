# 家具契约

本页定义家具资产身份、坐标系、原始/渲染/碰撞代理、有限交互表面与查询语义。坐标/单位引用 [坐标契约](coordinates.md)。家具几何与表面定义属于 `furniture`；交互意图/接触语义属于 `interaction`；候选生成由 `refinement`/`generation` 负责；验收属于 `verification`。

## 资产身份与版本

- 每件家具必须有稳定唯一 ID（如未来 `chair_001`）、来源、许可、版本与 SHA-256；统一注册表位于 `configs/assets/project_assets_v1.json`。
- 当前 `model/chair.json` + `model/chair.obj` 是 `furniture.legacy_hard_chair` 的只读基准资产（迁移关系见 [资产准备指南](../guides/asset_preparation.md)）。
- 资产合法性自动检查：米制单位、原点/轴声明、有限有序座面/地面、有界非空碰撞盒、唯一组件名、有限表面与对应盒体一致性（如扶手/靠背顶面）。
- 不得按家具名称硬编码交互逻辑；目标算法通过资产表面/区域 ID 与通用支撑面描述驱动。

## 原始网格、渲染网格与碰撞代理

| 概念 | 含义 | 当前实现 / 契约 |
| --- | --- | --- |
| 原始 CAD 网格 | 资产来源几何（OBJ/网格顶点/面）；保存原 CAD 三角面索引与面身份 | `model/chair.obj`；L5 闭合原 CAD/定向三角面/表面分区哈希；R4-C 提供源面映射 |
| 渲染网格/场景 | Blender 视角使用的外观网格/场景（视觉、预览、标注），不等于碰撞/验收用几何 | `legacy_chair_blend` 本地场景（忽略资产）；Blender 空镜/视频渲染；不得将渲染外观作为接触/碰撞代理 |
| 碰撞代理 | 简化几何（当前为盒体 AABB 列表 `collision_boxes`）用于碰撞/穿入/盒 SDF 与放置算法 | `model/chair.json` 的 `collision_boxes`（12 个部件）；当前椅盒与 `seat_contact` 一并定义；与真实三角面复核（Refiner/碰撞金标准不同）需显式记录 |
| 有限交互表面 | 从原始 CAD/碰撞代理定义的有限表面区域（surface 名称、角色、法向轴/偏移、切向范围、原面索引） | R1 `chair_regions.json`：`support/back/ground/side` 等；R1 finite surfaces 在 `research/furniture_placement/finite.py`；Refiner/Unified 的座面/扶手有限面；R4 统一 |

## 坐标系与家具系基准

- 当前家具系按 [坐标契约](coordinates.md)：原点座面上表面中心，`+X` 坐者右侧，`+Y` 家具前方，`+Z` 向上；`floor_z` 当前为 −0.45 m；`seat_contact` 定义座面有限矩形（`x:[-0.23,0.23]`, `y:[-0.22,0.22]`, `z:0.0`）。
- 家具资产可声明不同原点/地面；所有模块必须读取资产声明而不是硬编码 −0.45/0，并记录资产版本/哈希。
- 家具系与原生人体轴映射见 [SMPL-X 契约](smplx.md) 与坐标契约；地面基准差异（Placement/expanded/Refiner 的椅地面相对资产 vs 历史 L5 地面 0）见 [验证契约](verification.md) 差异表。

## 有限表面与查询语义

- 表面定义字段（目标统一契约）：`surface_id`/`name`、角色（`support/back/side/ground/enclosure/outer` 等，角色是接触语义不是几何）、所属组件、外向法向（轴与方向）、切向边界（矩形/多边形范围）、原 CAD 面索引/集合、是否有限、可达/净空定义、资产版本。
- 查询输出：点/顶点/采样集的外向法向间隙（有符号，米）、切向投影是否在有限边界内（含边界闭合规则）、最近点、实体盒距离、有限面最近点；无有效采样或无候选时在 Hit 中返回对应状态，数值字段为 `None`。
- 接触容差：原始下限 −0.1 mm 数值容差与上限 5 mm 等阈值由版本化阈值文件（`thresholds.py` / 配置）拥有，`furniture` 只提供几何，`verification`/`interaction` 使用阈值。

## 现有实现差异（未统一，不得写成已统一）

- `model/chair.json` 的碰撞盒是简化 AABB 与 `seat_contact` 矩形；Placement R1 `chair_regions.json` 另行定义 `support/back/ground/side` 区域与 `side_sign`（不修改 `model/chair.json` 以保持图像路线 CAD 指纹，见 R1 SPEC）。
- Geometry Refiner v2 的座面/扶手精修使用盒、有限座面与扶手几何；Placement R1-B 用区域化硬椅盒、有限 surface 与 side band（虚拟侧带 `(5,50]` mm）；历史 L5 用闭合原 CAD、定向三角面、表面分区哈希与显式接触采样。四者不能互相替代或交换通过率。
- 人体区域与验证遗留项（不属于家具几何）：599 个未分配三角面、未注册区域组合含头部、跨区域边界面归属、虚拟侧带与实体净空关系；详见 [验证契约](verification.md)。

## 所有者与迁移回归

- 目标所有者：`furniture`（原始/渲染/碰撞代理、有限表面与查询）；`interaction` 只引用表面/区域 ID 定义交互语义；`verification` 只消费几何并独立判定。
- 当前来源：`model/chair.json`/`chair.obj`、`code/azimuth/geometry.py`/`collision.py`（盒体/SDF）、R1 `research/furniture_placement/{assets,finite,signature,regions}.py`、Unified `_core/cad_contract.py`、Refiner `contact_geometry.py`/`upper_refiner` 有限座面逻辑。
- 迁移回归（R4/R6）：资产合法性与哈希拒绝；有限面法向/边界/原面索引夹具；与旧实现逐例距离/接触证据等价；不因架构迁移改变碰撞/接触阈值和 R1 历史结论。

## R4-C 家具边界

由 pipeline 从 adapters.assets 获取已授权、经内容验证的成员，将身份与路径传入 furniture。家具层仅依赖 core 与基础库，提供家具系米制几何，不裁决交互、静力或物理通过。expanded 在人体初始化前校验硬椅，保留原碰撞盒和座面算法。

原始 CAD 与 authoring 场景摘要、盒代理、有限区域分别保留。未知原点为 None。家具 OBJ 按正的一基索引读取三角形与凸平面四边形，后者沿 0–2 分割。source_face 由零基三角面编号回指零基源面；登记翻面交换后两点。拒绝非法、重复索引面与退化面。mesh_sha256 绑定小端 float64 顶点和 int64 定向面序列，cad_sha256 绑定文件字节。有向边成对仅说明边闭合，不推断外法向或实体内外。

区域在同一网格内按排序面集比较，等集为别名，真包含、部分重叠和不交分别报告。triangles 取去重并集。点投影在三角形外时比较三条线段，等距规则见下文。gap 是所选面有向法向间隙，distance 是有限面欧氏距离。盒实体距离内部为零，可显式请求有符号盒距离。无区域或无样本分别返回 no_candidates、no_samples。历史 floor 是无限平面，lateral_outside 为虚拟区域。

### R4-C.1 闭边与等距处理

单个矩形或三角形包含边界。三角形的局部法向按登记绕序确定，不推断实体内外。对边向量 e、单位法向 n 和投影点 q，令 u = n × e，δ = q − 边起点。闭半空间判据为 u·δ ≥ −B。B = ε (16 |e| max(|e|, |δ|) + 2 Σ |uᵢ qᵢ|)，量纲为平方米。ε 为 float64 机器精度。两项分别留出局部向量运算与坐标舍入余量。加载时仍按原规则拒绝退化面。此界限不用于接触或穿入认证。

区域先计算各有限三角形最近距离。仅距离不超过最小值乘 (1 + 8ε) 的面参与并列，零距离只并列零距离。并列时优先投影落在闭面内的候选，再取最小三角索引。折角、间隔和不同朝向的等距面遵循同一规则。最近点、距离、间隙、法向、投影状态与组件均取自同一选中面，不跨面拼接。远处平面上的有效投影不填补孔洞。
