# Course-8.2.1 训练及验收边界

本次发布保存四个课程训练入口的工程代码及可移植说明。模型、优化器、模板、训练集和本地运行记录均留在项目内，Git 不保存实验资产。原研究项目的发布关系不变。

## 更新授权

短跑、正式、恢复、失败尝试共用同一授权与运行身份。授权方预先在项目 outputs/experiments/<run_id>/ 下准备 authorization.json，字段为 run_id、authorization_id、model_name（local、regression、gate 或 decoder）、max_real_updates（正整数）。同目录提供 status 为 FROZEN 的协议，schedule.max_real_updates 必须相同。仅授权进程设置 AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1、AZIMUTH_COURSE_RUN_ID 和 AZIMUTH_COURSE_PROTOCOL_SHA256，传入 --protocol 与该目录下独立的阶段输出。协议修订只更新协议摘要，禁止更换运行身份或删除账本。旧命令仅作历史记录。未提供这些材料时不允许真实更新。

首次阶段创建项目内持久账本，同一时间仅一进程进入。每次更新前预占，返回后确认。无法确认的预占计入已消耗。BUDGET_EXHAUSTED 表示余额为零，INSUFFICIENT_AUTHORIZED_BUDGET 表示余额不足以完成所请求阶段。恢复按实际追加步数扣账。失败不退已用额度。预算是本地执行约束，授权文件由操作者管理，不提供防恶意篡改的签名认证。

## Gate 推理与证据

默认 legacy_formal 必须匹配原始文件摘要。显式 course_candidate_accepted 仅接受登记的 G240，校验元数据、协议、数据、参数和分类统计。diagnostic_only 仅允许显式 --gate-checkpoint 加 --allow-diagnostic-checkpoint。新实验候选须另行审核登记才能进入推理。短跑通过凭证必须与同一协议、输入、上游及短跑文件绑定。课程推理不读取监督数据。

历史计划 254 次，失败短跑 12 次后重跑 12、正式 240、恢复 2，共 266，超出 12 次。原交付清单 170/171 匹配，扫描后覆盖 review/handoff.json 造成一项摘要过时。勘误保留原件。G240 与历史正式参数一致，48 例开发集概率质量改善未提高离散准确率。本次仅验证工程契约及非训练回放，未运行新的优化步骤。


## 账本检查与恢复

项目 outputs/experiments 下的 .course-writer.sqlite 控制并发，.course-updates.sqlite 保存 attempts 表。查询同一 run_id 的所有行，累计 committed_updates 与 reserved_updates，逐行 remaining_updates 是该次尝试结束时的余额。保留两个数据库及其 SQLite 恢复文件，禁止将丢失的账本视作续跑起点。异常后先核查剩余预算和协议，重新授权须另行审批。

Gate 短跑申请前检查完整 254 步计划，正式要求剩余至少 240 步，恢复限定为同目录 short/gate.pt 的 12→14。Local 使用项目物理根作为 --data-root 并显式提供数据目录。Decoder 的 B、C 如属于同轮授权，共用 decoder 账本。真实 Local 更新集成测试另需 AZIMUTH_COURSE_REAL_TEST=1 和独立测试授权目录下的 protocol.json，本轮不执行。
