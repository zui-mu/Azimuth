# 预测包与独立评分契约

## 权威与信任边界

唯一封装与重载实现为 `azimuth.pipeline.prediction`。实验进程依赖该接口。正式运行时不导入实验或历史训练脚本。正式 Expanded 仍读原选择链，输出 pose、mesh、checks 及原 stdout 和退出码。显式候选重放使用 `candidate_replay` 权限和 `pipeline.candidate_replay`，不通过环境变量选择模型。

冻结进程核对历史引用和版本。它产生输入账本、分离的评分引用及冻结协议。预测进程只能得到输入账本和外部固定的摘要。评分者独立持有输入、评分引用和预测批次封条的 SHA-256。调用者须从受信交接取得这些摘要，不能将攻击者重写的文件与自报摘要一并当作可信依据。进程内读取追踪用于复核已执行路径，不提供操作系统级安全隔离。

## azimuth.prediction/1

- 分母来自冻结任务 ID 列表。每项包含运行、任务、案例、外观、三视图联合身份和各图哈希、源文件集合版本、配置、候选、模板、CAD、碰撞区域、上下肢编码器、权重与 Source 归一化摘要。prediction_id 是任务的规范 JSON 摘要。算法为 2384 输入特征、69 输出的 FullBodyNet 与已有 geometry 精修。Source 取 geometry 300 步，Control 和 Expanded 取各自 600 步。
- 独占新建 `predictions/<task_id>/`。写 initial.npz、final.npz 后才独占写 receipt.json。两份姿态沿用 [SMPL-X](smplx.md) 的 13 字段、零体型、原生 55×3 轴角弧度及原生三轴米制平移，前向后是家具系米。精修前立即独立复制。阶段文件及其原生数组分别校验 SHA-256。批 seal.json 绑定每项收据摘要和输入账本。
- 任务执行状态、是否有输出、精修方法和回退原因独立。unchanged 表示原环境检查未触发精修，unresolved 表示没有可接纳的消碰候选，仍保存初始结果。失败写 error，未完成、缺件、篡改或身份错配不得成功计分。重复写拒绝。空分母、重复 ID 拒绝，缺失任务继续计入登记总数。
- 评分可读原图及相机、任务身份、授权的参考原姿、参考关节和高度、历史评分、已登记的人体和家具及封存预测。评分进程禁用 torch.load 与预测网络。公共人体重建关节和网格，复算含根的 22 关节绝对误差、去根 21 点、绝对 55 点、投影、足高、漂移及历史环境判定。方法、图像观测数与像素误差变化来自封存运行时诊断。左右抬脚使用历史 >8 mm 定义。旧座面布尔取有限区域非空最小间隙落在闭窗 [−0.1,5] mm，单侧和双侧接近数仅作诊断。
- [独立验证](verification.md) 分别保存 expanded/1 和 body/1 联合检查证书及历史分数。环境代理盒与地面通过不等于交付。无事前声明时接触、支撑集合和静力均 NOT_CHECKED。禁止从预测或参考推断承重，完整认证权限关闭。

## 生命周期和复跑

选择物理根内新的 `outputs/local_audit/architecture-r5a-<UTC>` 空目录。Python 3.12，PYTHONPATH 指向当前源码 src 和已声明的本地依赖。以下命令在源码根运行，参数依次为物理项目根、该目录名、输入 SHA-256、封条 SHA-256 和引用 SHA-256。冻结与预测命令分别打印协议与封条摘要，输入与引用摘要取自已核验的协议。

```text
python -B -m experiments.freeze_candidates PROJECT RUN
python -B -m experiments.predict_candidates PROJECT RUN INPUT_HASH
python -B -m experiments.score_candidates PROJECT RUN INPUT_HASH SEAL_HASH REFERENCES_HASH score1 --mode historical
python -B -m experiments.score_candidates PROJECT RUN INPUT_HASH SEAL_HASH REFERENCES_HASH score2 --mode historical
```

三候选定向入口只登记八组已见回归输入。预测、协议、引用、逐例评分、失败和调用证据随实验长期保留于项目内，不进 Git。临时特征只在进程内存在，重评分不依赖它们。禁止用新跑分覆盖历史证据。

## 历史依据与重评

- 冻结与历史重评分共用 experiments.historical_inputs.history。预先固定三份旧锁及两个成绩文件的 SHA-256。blind 用 blind，devel 和 standard 用 development，regression 用 seated_pose_continuation 的 acceptance。只有 acceptance 的历史键接受反斜杠并相对原研究目录解释。重复身份、缺项、来源或摘要不符都不能声明历史等价。32 份 RGB/相机及参考索引逐项核对。standard 的 quality.json 仅由已锁索引的逐例摘要绑定。评分进程重建旧引用，推理进程不访问这些文件。
- 默认 historical 模式要求非空登记分母上全部评分完整，精修前后指标、判定、方法、漂移、图像诊断与旧值精确相同。退出码必须为零且 metrics.json 的 equivalence_status 为 PASS，compared 和 exact 均等于 total。两次一致只说明可重复。执行状态、评分完整性、历史一致性、末态物理判定分列，unresolved 可以等价，物理失败仍保留。
- 普通 --mode score 允许历史数据缺席或不一致，仍需封条、输入和获授权的评分参考。此时 equivalence_status 为 NOT_REQUIRED，不授予历史等价。已知来源外的新输入不进入历史回归。
- score1、score2 保持兼容。独立重评应使用外部新审计目录名（architecture-r5a1- 加 UTC 时间戳，预先创建），保留原预测批次身份。evaluation_id 取 eval- 加 1–63 位英数、连字符或下划线，首位英数。目录独占，evaluation.json 绑定输入、封条、参考、策略、线程、评分器版本与源码摘要。保存审计目录时连同来源批次一并保留，禁止覆盖。

```text
python -B -m experiments.score_candidates PROJECT RUN INPUT_HASH SEAL_HASH REFERENCES_HASH eval-third --output-run NEW_AUDIT --mode historical
python -B -m experiments.expanded_scope PROJECT LOCK_FILE [LOCK_FILE ...]
```

正式黄金资产复核以固定版本注册表摘要和 Expanded 的必需角色、资产包独立构造预期声明、验证及消费记录。逐个核对角色、版本、权限、摘要和访问范围。历史检查器的固定计数告警留档，不能删除资产或改写旧锁来消除。
