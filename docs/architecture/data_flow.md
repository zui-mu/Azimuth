# 数据流与阶段边界

本页描述流程级数据流与状态；字段/坐标/单位定义由各契约拥有，不在本页重复。当前与目标的架构图见 [当前 vs 目标](current_vs_target.md)。

## 目标生成/重建主流程

```mermaid
flowchart LR
    INPUT["家具 CAD/资产版本 + 指定人体模板 + 输入图像/相机"] --> OBS["perception<br/>观测/可见度/置信度"]
    INPUT --> CAM["camera<br/>标定与投影"]
    INPUT --> FUR["furniture<br/>有限面/碰撞代理"]
    INPUT --> HUM["human<br/>SMPL-X 前向"]
    CAM --> REC["reconstruction<br/>三角化/观测校准/姿态重建"]
    OBS --> REC
    FUR --> REC
    HUM --> REC
    REC --> INT["interaction<br/>交互语义/接触候选/承重类型"]
    INT --> REF["refinement<br/>可微约束精修候选"]
    INT --> GEN["generation<br/>候选生成/多样性"]
    REF --> GEN
    GEN --> VER["verification<br/>独立严格验收"]
    REF --> VER
    HUM --> VER
    FUR --> VER
    ADP["adapters<br/>Blender/视频/外部模型"] --> OBS
    ADP --> CAM
    ADP --> HUM
    VER --> OUT["pipeline/cli 状态、可编辑姿态/网格与证据"]
```

## 观测 → 交互 → 候选 → 验收的数据传递

1. **观测**：`perception` 从图像/相机输出绑定身份、可见度/置信度、有效掩码和图像证据；不读参考姿态/评分标签。`reconstruction` 在合法观测上做三角化、观测校准与姿态求解。
2. **交互语义**：`interaction` 引用 `furniture` 的表面/区域 ID 与 `human` 的区域 ID，定义交互类别、接触目标、承重/轻触/邻近关系和镜像商类；不读取最终验收阈值。
3. **候选提出**：`refinement`/`generation` 使用可微代理目标与几何/观测约束产生候选姿态/网格；输出候选而非合格声明；保留搜索轨迹、预算、seed、前后差异与回退原因。
4. **独立验收**：`verification` 从候选姿态重新经 `human` 前向得到网格，按冻结规则计算碰撞、穿入、有限面接触、自交区域、地面、关节限位、支撑等逐项证据与判决；验证器不调用候选生成器的损失或成功字段作为判据。
5. **追溯与输出**：`pipeline` 管理阶段状态/错误/恢复；`cli` 解析参数与公开调用；`adapters` 负责外部场景读写。每个阶段输出保存输入/配置/资产/权重哈希、阈值版本与分母。

## 当前运行数据流（作为迁移对照）

- **expanded**：三图 + 相机目录 → `predict.py` 读取 `outcome.json`/`decision.json` → `run_study.load_model`（经 `geometry_study`/`full_body`/`full_body_refinement_study/refine`）→ tokens/前向/精修（`refine.detect/optimize/clear/seat_gap`）→ `checks.json`/pose/mesh；其中混合了训练模块、评分评估导入与历史 outputs 路径。
- **Unified v1**：三图 + 相机 + 家具 → 冻结前端/三角化/local → 冻结回归/门控/手部解码 → 原生 pose/translation + 网格/关节；评分在包外。
- **Geometry Refiner v2**：Unified v1 输出 + CAD + 三图线索 → 受限精修搜索/保护 → v1_/refined_ 两组数组 + trace。
- **pilot**：三图/多视角 + 相机 + 空镜/CAD → G1/粗姿 → M1 观测校准 → 可选 B1/B2 后处理；`wholebody_eval` 同时编排、策略选择与评分；研究资产回读经 Blender。
- **placement R1**：家具几何 + 区域/限位/中性模板 → 类别规则/种子 → 生成/（诊断）优化 → 独立 verifier；不读图像/相机/配准/参考姿态。

## 明确的数据流边界

- 运行输入与训练/评分真值隔离：生产推理只接允许的标定/图像/相机/家具/模板/显式模型资产；参考姿态、参考网格、评分标签只在评分/实验侧读取。
- 模型资产与版本通过清单/哈希流入；pipeline 不解释资产内部业务语义，只把资产身份传给对应模块。
- 验收输出不可被上游修改；“不通过”必须保留原因分类与失败例，不得只输出通过候选。
