# 训练数据来源、规模与划分

本页记录四份自训练模型训练时的真实数据规模、来源与划分。Course-2 没有重新训练，也没有调用 `optimizer.step()`；训练验证均为检查结构、权重、前向/损失/反向与零更新边界。

## 1. Contact Gate（`gate_240.pt`）

| 项目 | 数值 |
|---|---:|
| 训练家族 | 8 |
| 训练三图组 | 96（每侧 2 行，共 192 行） |
| 训练活动手类别 | rail 32 / thigh 32 / free 32 |
| 训练非活动手对照 | 96 行，标签固定为 free |
| 开发家族 | 4 |
| 开发三图组 | 48（共 96 行） |
| 开发活动手类别 | rail 16 / thigh 16 / free 16 |
| 开发非活动手对照 | 48 行 |
| 特征 | 6 维：`rail_second_patch_m`、`thigh_second_patch_m`、`valid_patch_fraction`、`multi_view_palm_confidence`、`normal_available`、`canonical_normal_down` |
| 状态顺序 | rail / thigh / free |
| 家族与 RGB 隔离 | 训练 8 家族与开发 4 家族不重叠 |
| 已冻结开发数据 | `training/datasets/contact_gate_data.json`（202 KB，仅此 96/48 组特征，不含完整历史实验目录） |

训练监督只使用活动手分类交叉熵与 0.25 权重的非活动对照交叉熵；左侧镜像规范与距离先验由训练/推理共享的 `DistanceGate` 保留。开发集评分的混淆矩阵与逐组结果由 `training.train_classifier --evaluate` 独立计算。

## 2. Local Correction（`local.pt`）

来自 `azimuth-stage1-geometric-20261124T085008-0600` 的几何缓存数据。训练只读取 22 个几何观测点、质量、相机标定与家具座面/地面高度，不读取 RGB。

| 分集 | 行数 | 用途 |
|---|---:|---|
| 训练 | 531 | 拟合世界/局部常数，并训练 `ResidualModel` |
| 验证 | 123 | 选择权重（world/local 最终均选择 step 540） |
| 内部留出 | 138 | 仅评估，不用于选权 |
| 历史归档 | 176 | 仅评估，不用于选权 |
| 固定网格回归 | 26 组案例 | 仅评估 |

家族、数值姿势和 RGB 哈希与其余评估分集不重叠。骨盆常数只使用床沿和长凳（`bench`/`bed`）训练记录。Course-2 未复制完整历史训练数据；`--dry-run` 使用 8 行确定性几何验证夹具，仅验证真实网络与损失计算，不报告为历史验证成绩。

## 3. Pose Regression（`regress900.pt`）

来源 `azimuth-upper-20261125T005937-0600/run_upper.py`，上游为冻结足点 1200 步模型（`azimuth-c1-stabilize-20261125T002422-0600`）。

| 分集 | 规模 | 用途 |
|---|---:|---|
| 旧训练 | 531 行 | 与新增 96 行共同训练 |
| 新训练 | 96 行（与 Contact Gate 同源 96 组） | 训练/选权 |
| 开发 | 48 组 | 选权与 guard |
| 固定手部监督 | 左 780 / 右 778 个手部顶点 | 整手表面与接触损失 |
| 最终评估 | 541 组三图 | 正式评估（仅历史记录，Course-2 未重跑） |

两候选（`regress`、`ik`）各 1200 步；每 300/600/900/1200 步冻结开发评分，最终 `regress` 选择 step 900，`ik` 选择 step 1200（推理正式采用 `regress900.pt`）。训练只更新 `regressors.*` 与 `states.*`；`backbone`、SMPL-X 体型和手指姿态保持冻结。监督包括姿态/关节/腕/掌/法向、可见上肢重投影、扶手正负几何、手状态分类、配对手差、整手表面接触损失与 IK 正则。

## 4. Target Decoder（`decoder_30.pt`）

来源 `azimuth-upper-rail-forward-20261125T061138-0600/train_forward.py`，继承原先 mirror、wrist、rail-SDF 三代训练实现。

| 项目 | 数值 |
|---|---:|
| 训练 | 96 行（新训练切分） |
| 开发 | 48 行（新开发切分） |
| 旧开发 | 123 行（仅评估记录） |
| 冻结主干 | `regress900.pt` step 900 |
| 冻结身体 | 49 个非手臂关节 + 根平移 |
| 训练起点 | 零训练反事实：旧 150 步 decoder（`decoder_150.pt`） |
| 正式步数 | 候选 30..240，每 30 步；推理使用 `decoder_30.pt` |
| 优化器 | AdamW，峰值 lr 0.00018，余弦退火至 0.00004，weight decay 0.002，全局梯度裁剪 4 |
| 损失项 | 15 项，见 `configs/training/target_decoder.yaml`（最终 wrist/前向/掌心接触/整手净空/SDF 缓冲与穿透/第二掌区上限/避让阀值等） |

训练监督包括参考腕位置与姿态、掌区表面、第二掌区高度上限、扶手 SDF 缓冲与严格内部穿透、前向避让与上抬阀值、IK 肘部监督和整手表面接触损失。

## 数据边界

- Contact Gate 数据文件为唯一进入课程仓库的训练数据文件；其余三份模型只保存来源路径、规模与划分文档，未复制历史实验目录、参考网格、人工标点、评分标签或封存 holdout。
- 正常推理源码 `src/` 不导入 `training/`、数据文件、损失或历史输出目录。
- 所有 dry-run 输入若为合成夹具，均在相应 JSON 与 `docs/training.md` 中明确标注。
- Course-7.1 统计：Course-6 训练清单 96 行实际对应 72 个唯一参考姿态（24 对 plain/varied 外观重复），不得把同姿不同外观计为独立训练姿态；开发 48 行对应 36 个唯一姿态；本轮未生成新训练数据。
- 训练数据根/清单/证据路径现可通过显式参数或 `AZIMUTH_COURSE_*` 环境变量指定；课程正式推理不读取训练数据、参考姿态或评分标签。
