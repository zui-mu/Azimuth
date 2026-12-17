---
id: azimuth/research/furniture_placement
parent: azimuth/research
status: candidate
owns: [research/furniture_placement]
---

# 家具摆放：小而精切片

## 职责（Responsibility）

给定一份区域化的家具几何与一个中性 SMPL-X 模板，生成静态候选并对合格项去重。以下输入隔离适用于 geometry_only。
不读图像、相机、配准、参考姿态或既有推理结果。只回答"这把家具上能成立哪些交互"，不预测动作风格。
合法性与去重由从姿态重新前向得到的网格判定，生成器自己的目标值不参与验收。
研究线的总体依赖与放行状态见 [研究运行时](../SPEC.md)，全局取舍见 [架构](../../architecture.md)。

## 对外公开入口（Public Surface）

- `assets.py` 提供 `FurnitureAsset` 与 `JointLimits`：载入 CAD、区域标注与限位表，命名或范围不一致即拒绝。
- `regions.py` 提供 `body_regions`：把皮肤权重关节列转换为顶点归属，每个顶点只属于一个部位。
- `thresholds.py` 是唯一阈值来源，带 `THRESHOLDS_VERSION`；生成器不得自带阈值。
- `signature.py` 提供 `signature`、`mirror_class` 与 `role_gaps`，按下方类别签名归并等价类。
- `verifier.py` 提供 `verify(pose, translation, body, furniture, limits, spec)`，返回逐项数值与 `verdict`。
- `generator.py` 提供 `seed_for`、`Budget`、`Seeds` 与 `run(spec, body, furniture, limits, seeds)`。
  确定性、CPU：同 seed 同输入逐位复现；可行初值原样接受，不可行时做受限修正，失败返回原因而不降级。
- `evaluate.py` 提供 `Plan`（预注册种子与留出）、`run_plan` 与 `summarize`；
  `__main__.py` 先写计划再运行，拒绝覆盖既有目录。
- `python -B -m furniture_placement --report <新目录>` 在 `research/` 下执行，写出逐例 JSON 与会话记录。
  v2 默认 geometry_only。旧命令隐式热启动语义已停用。第一轮历史记录见 [报告](report.md)。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 只依赖 [核心重建](../../code/azimuth/SPEC.md) 声明的公开几何入口、[资产](../../model/SPEC.md) 与本包源码。
  自交与区域接近度复用 `azimuth.collision`，不复制冻结包内的私有实现。
- 不导入 `unified_v1` 或 `geometry_refiner`，不读它们的运行目录、权重或封存证据。
- 不修改 `model/chair.json`：区域标注放在独立的 `chair_regions.json`，避免改变图像路线的 CAD 指纹。
- 独立生成和调参禁读参考及历史结果。仅 reference_seed_diagnostic 接受显式参考，结果单列。

## 数据契约与不变量（Data Contract & Invariants）

- 家具：`chair.json` 提供盒体与地面，`chair_regions.json` 把盒体名映射到角色
  `support`、`back`、`side`、`ground`、`enclosure`、`outer`。名称、范围、`floor_z` 不一致即拒绝载入。
  角色是接触语义而非几何：`support` 与 `back` 可承载或触及，`side` 是家具侧旁的接近带，
  `outer` 是结构件不可交互。
- 人体：中性模板，`beta=0`、比例 1.0、55 关节、10475 顶点与冻结拓扑。手指不冻结在 `hands_mean`，
  30 个手关节是自由变量，否则无法表达"指尖搭着"。
- 位姿：`pose[55,3]` 原生轴角，`translation[3]` 原生轴序。米用于几何，报告用毫米与度。
- 类别签名 `S = (M, C, A, P)`，在家具系内定义：
  `M ∈ {load, incidental, proximity}`；`C` 为人体制部位与家具区域角色的接触对集合；
  `A ∈ {above, below, beside}`；`P ∈ {upright, squat, reclined, inverted, kneeling}`。
- 等价取同一家具刚体变换与矢状面镜像，全部镜像商类各保留一个代表元。粗方位 `beside` 吸收前后左右，
  因此"站在左边＝站在右边"；正坐与倒坐只能由 `C` 区分，不能由 `A` 区分。
- 验证器的几何输入只来自一次 `pose → 前向 → 网格`。穿模、自交、限位、地面与类别目标各自独立报告。
  独立验证器用 body_regions 将 SMPL-X 蒙皮关节列映射为解剖区域顶点，再将所得集合交给核心自交函数。
  37 个注册区域对沿用原配置。缺区域或完整三角面时拒绝检查。混合归属三角面另计覆盖。
  阈值集中在一处并带版本号，生成器与验证器共用。可微代理沿用原预算与经验缩放，零损失不证明网格验收通过。
- 接触语义版本为 `placement-contact/2`。原始区域按盒边界推导法向，座板顶、椅背正面与顶沿分别登记。
  以米计算，切向投影含边界。外向法向间隙允许原下限 −0.1 mm 的数值容差，接触上限 5 mm。
  无有效采样时报告 null。先按未舍入距离判定，再输出毫米。实体盒仍单独负责相交与穿入。
- `sit_seat` 要求左右大腿各自接触座面。`lean_back` 另要求躯干接触椅背正面，通用上限与 8 mm 同时约束。
  `touch_back` 允许任一手接触已标注的椅背正面或顶沿，任一大腿座面支撑候选即拒绝。
  `stand_beside` 同时检查全网格最近实体距离和有限侧旁距离，均须在 (5, 50] mm。
  侧旁以 side_sign 指定的一侧及其矢状镜像为准，不进入接触集合。地面独立检查。
- `surface_evidence` 按表面和解剖部位记录采样、有效皮肤顶点、法向间隙和落点。`contact_checks`
  给出 ALL、ANY、FORBIDDEN 或 PROXIMITY 子判定。签名仍以角色归并，证据保留具体面。
  有限面目标共用标注和解剖区域。自交仍按固定稀疏点距离近似。旧盒目标限参考诊断。
- 落盘先预注册后运行：入册必须是通过验证器的样本，拒绝样本保留原因分类。同 seed 同输入必须逐位复现。
- 入册字段固定为：`furniture_asset_sha256`、`body_template_sha256`、`spec_id`、`signature`、
  `mirror_class`、`pose`、`translation`、`seed`、`budget`、`verifier_report`、`thresholds_version`、`command`。
  拒绝记录同样入库，字段为 `spec_id`、`seed`、`reasons`、`verifier_report`。
- 预注册留出：`touch_back` 整族不参与后续训练，只做验收；它当前也尚未通过，因此同时是失败证据。
  镜像商类去重按 `mirror_class` 归并，每个商类恰好保留一个代表元。

## 关键取舍与已知边界（Decisions & Known Limits）

- 静态摆放不检验重力平衡。这是明确取舍，代价是可能出现重心悬空但几何合法的构型。
- 第一版切片只有一把带椅背硬椅、中性体型、**四个**交互类别：坐座面、背靠椅背、手触椅背、椅旁站。
  该椅子的 `rail_*` 是座面下横撑且 `armrests` 不存在，故切片内没有"搭扶手"这一载体。
- 两类被实测判为在本椅上不可行，记录为证据而不伪造通过：
  - 蹲座面：平移面扫描未找到避开椅背的位置，最接近处仍与后立柱和椅背有 404 个相交三角面。
  - 躺座面：本椅只有 28 mm 厚座板与座后 155 mm 处的一道椅背，没有可供躺下的承托面。
- 生成器只证明可行、不证明自然。可行初值会被直接接受，因此本切片不声称"从零生成"一种新姿态；
  旧版六条通过均在初值返回，冻结 R1-B 重验通过零条。自然性先验与从零生成属后续放大。
- 生成器与验证器共用限位与阈值，样本会贴近边界。护栏是预注册留出一整个 spec 家族与一组镜像商类。
- 任意网格解析、体型（`betas`）、批量生成、`below` 与 `enclosure` 类交互均不在本切片内。

### R1-C 实验身份与复跑

v2 CLI 默认 geometry_only。使用 --assets 指向包含 chair.json、chair_regions.json、joint_limits.json 和 smplx/SMPLX_NEUTRAL.npz 的目录。
--regions 可显式绑定等价的历史 LF 区域标注。旧目标诊断须提供 --mode reference_seed_diagnostic --reference <姿态文件> --objective legacy。
去掉 --objective legacy 得到同热启动的有限面组。诊断站姿使用旧固定预设，独立模式从中性模板前向、座面与地面构造。
历史 v1 注册表仅读取。旧输入与损失可以回放，验收统一使用 R1-B。旧计划不能直接执行。
azimuth.placement_plan/2 锁定类别、留出、算法版本、种子序列、模式、目标和完整预算。
azimuth.placement_registry/2 同时记录初值、最终值、逐步损失、输入与网格哈希、时间、验证器收据、失败原因。
seed 是复跑标识。局部 NumPy 按 sampling_seed 固定采样。没有随机初始化或随机优化，不以重复 seed 计独立来源。
