# 训练数据来源、规模与划分

本页记录四份自训练模型训练时的真实数据规模、来源与划分。Course-2 没有重新训练，也没有调用 `optimizer.step()`；训练验证均为检查结构、权重、前向/损失/反向与零更新边界。Course-8/8.1/8.2 的授权真实训练与数据重建分别见对应章节；Contact Gate Path A/B 特征重建、288 条逐手记录、同姿不同外观重复观测和分集隔离在下表与后续条目中同步更新。

## 1. Contact Gate（`gate_240.pt`）

| 项目 | 数值 |
|---|---:|
| 训练家族 | 8 |
| 训练三图组 | 96（每侧 2 行，共 192 行；72 个唯一数值姿态，24 条同姿不同外观重复观测不计为独立姿态） |
| 训练活动手类别 | rail 32 / thigh 32 / free 32 |
| 训练非活动手对照 | 96 行，标签固定为 free |
| 开发家族 | 4 |
| 开发三图组 | 48（共 96 行；36 个唯一数值姿态，12 条同姿不同外观重复观测） |
| 开发活动手类别 | rail 16 / thigh 16 / free 16 |
| 开发非活动手对照 | 48 行 |
| 特征 | 6 维：`rail_second_patch_m`、`thigh_second_patch_m`、`valid_patch_fraction`、`multi_view_palm_confidence`、`normal_available`、`canonical_normal_down`；输入来自 Regression `upper.seed_pose`、SMPL-X 顶点/关节、家具几何与冻结 Local 证据 |
| 状态顺序 | rail / thigh / free；左右顺序 left / right |
| 家族、姿态与 RGB 隔离 | 训练 8 家族/72 姿态与开发 4 家族/36 姿态及各自 RGB 哈希无交集；按 family、数值姿态哈希、pose_anchor、图像哈希与 uid 独立核对 |
| 已冻结开发数据 | `training/datasets/contact_gate_data.json`（202 KB，仅登记 96/48 三数组的 288 条逐手记录，不含完整历史实验目录） |
| Course-8.2 允许读取 | 仅 `new_train` / `new_validation`（96/48 组）；`new_test`、`blind_plain`、`blind_varied`、`historical_ai`、`old_internal`、`old_archive`、`old_armchair` 与封存数据从不打开 |

训练监督只使用活动手分类交叉熵与 0.25 权重的非活动对照交叉熵；非活动手采样与标签来自 manifest 的明确接触/非活动身份，不参与推理特征。开发集评分的混淆矩阵与逐组结果由 `training.train_classifier --evaluate` 独立计算。Course-8.2 数据路径：
- Path A：课程登记 `contact_gate_data.json` 与历史 `gate_training/data.json` 结构化比较，288 条逐手记录、全部字段、特征与顺序一致（最大绝对误差 0）。
- Path B：`--prepare-data --data-root ... --manifest ... --evidence-root ... [--reference-data ...] --out-dir ...` 使用底层 `load_new_split`/`load_evidence`、真实人体/家具资源、官方 Regression (`upper.seed_pose`) 与共享 `GeometryFeatures` 重建 288 条记录；冻结 Local 证据处于本地校准之后阶段；不调用会自动打开全四 split 的 Regression `load_datasets()`，不读参考姿态/网格进入特征，不读历史 Gate 输出概率。重建结果与历史及登记夹具均最大绝对误差 0、均值/中位数/P95 0、超容差 0。两条路径各自报告，未相互复制或混为一次验收。

## 2. Local Correction（`local.pt`）

来自 `azimuth-stage1-geometric-20261124T085008-0600` 的几何缓存数据。训练只读取 22 个几何观测点、质量、相机标定与家具座面/地面高度，不读取 RGB。

| 分集 | 行数 | 用途 |
|---|---:|---|
| 训练 | 531 行（337 个数值姿态哈希 / 343 个 pose_anchor，188 组同姿不同外观，66 family；bed 80/bench 80/hard_chair 216/armchair 155） | 拟合世界/局部常数，并训练 `ResidualModel` |
| 验证 | 123 行（79 个数值姿态/79 个 pose_anchor，44 组同姿不同外观，15 family；bed 20/bench 20/hard_chair 48/armchair 35） | 选择权重（world/local 均自动选 step 540） |
| 内部留出 | 138 | 仅评估，不用于选权 |
| 历史归档 | 176 | 仅评估，不用于选权 |
| 固定网格回归 | 26 组案例 | 仅评估 |

训练/验证按 family、数值姿态、pose_anchor、RGB 哈希和 anchor 检查零交集；22 个观测点有效率为 100%（训练 531/531、验证 123/123），监督有效分母：训练 foot 2124/2124、hand 4248/4248、palm_normal 1061/1062（1 个缺测）、pelvis 531/531；验证 foot 492/492、hand 984/984、palm_normal 246/246、pelvis 123/123。配对数为训练 physical 136 / hand 89、验证 32 / 15。缺测由 coverage/有限性掩码排除，不以无条件填零伪造监督。课程训练通过显式 `--train/--validation/--data-root` 读取，不复制历史训练目录，不读取 Blind/AI 或内部留出。

家族、数值姿势和 RGB 哈希与其余评估分集不重叠。骨盆常数只使用床沿和长凳（`bench`/`bed`）训练记录。Course-2 未复制完整历史训练数据；`--dry-run` 使用 8 行确定性几何验证夹具，仅验证真实网络与损失计算，不报告为历史验证成绩。

## 3. Pose Regression（`regress900.pt`）

来源 `azimuth-upper-20261125T005937-0600/run_upper.py`，上游为冻结足点 1200 步模型（`azimuth-c1-stabilize-20261125T002422-0600`）。Course-8.1 使用显式 `--data-root --manifest --stage1-root --evidence-root --initializer` 重新加载允许的四分集；不读取内部/归档/armchair test/blind/AI 或封存数据。

| 分集 | 规模 | 唯一数值姿态 / pose_anchor | family / 家具资产 | 用途 |
|---|---:|---:|---:|---|
| 旧训练 | 531 行（337 姿态，343 anchor；ID 343） | 337 / 343 | 66 / 7 | 与新增 96 行共同训练 |
| 新训练 | 96 行（72 姿态，72 anchor） | 72 / 72 | 8 / 2 | 训练/选权 |
| 旧验证 | 123 行（79 姿态，79 anchor） | 79 / 79 | 15 / 5 | 开发 guard/rank（不训练/不拟合） |
| 新验证 | 48 行（36 姿态，36 anchor） | 36 / 36 | 4 / 2 | 开发 guard/rank 与 48 例开发评测 |
| 固定手部监督 | 左 780 / 右 778 个手部顶点 | — | — | 整手表面与接触损失 |
| 最终评估 | 541 组三图 | — | — | 正式评估（仅历史记录，本轮未重跑） |

- 训练合计 **627 记录**：439 唯一 ID、**409 唯一数值姿态**、415 pose_anchor、74 family、9 家具资产（armchair 251 / bed 80 / bench 80 / hard_chair 216）；218 个相同数值姿态多行组（额外 218 行），其中 212 组同姿态不同外观；每记录 3 视角（627 个 view 目录/1881 视图条目）。
- 接触语义与监督有效性：旧训练手状态无标注 531；新训练 rail/thigh/hover 各 32；抬脚 null 323 / left 156 / right 148。旧训练 rail `(F,F)/(F,T)/(T,F)=494/33/4`，thigh `(F,F)/(T,F)/(T,T)=396/105/30`；新训练 rail/thigh 均为 `64/16/16`。证据 valid/total：旧训练 foot 2124/2124、hand 4248/4248、palm_normal 1061/1062、pelvis 531/531；新训练 384/384、768/768、191/192、96/96；旧验证 492/492、984/984、246/246、123/123；新验证 192/192、384/384、95/96、48/48。
- 训练/验证按 family、数值姿态哈希、pose_anchor、RGB 哈希、anchor 和 uid 全部零交集。参考姿态/参考关节/参考表面/接触标签只进入监督或独立评分。
- 采样：800 旧 batch（6400 抽取，类别 armchair/bed/bench/hard_chair 各 1600）+ 400 新 batch（3200 抽取，armchair）=9600 抽取；逐 step 独立重建对照一致（`sampling_comparison.csv`）。
- 训练只更新 `regressors.*` 与 `states.*`（24,485；冻结 1,154,287）；A 最终评估未运行，开发集 48 例 R0/R1 结果见 `docs/course81_regression_training.md`。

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
- Course-8.2 Contact Gate 统计：训练 96 组 = 72 唯一数值姿态 + 24 条同姿不同外观重复观测（plain 72/varied 24）；开发 48 组 = 36 唯一姿态 + 12 条重复观测（plain 36/varied 12）；Side rows 192/96，活动手三类均 32/16，非活动手 96/48。缺失或非有限特征、重复左手、缺失右手、重复/混合活动身份和跨 split family 重叠均被 `validate()` 拒绝。
- Course-8.1 Regression 统计：训练 627 行实际对应 409 个唯一数值姿态、415 个 pose_anchor，不能把 627 行计为 627 个独立姿态；开发（验证）171 行对应 115 个唯一数值姿态（old 79 + new 36）。所有分集筛选先于输入与监督加载；禁止分集从未打开。
- 训练数据根/清单/证据路径现可通过显式参数或 `AZIMUTH_COURSE_*` 环境变量指定；课程正式推理不读取训练数据、参考姿态或评分标签。
