# R0 分支用途与去留建议

以本地 Git 引用为准。除 WIP 外，被审计主题分支与 main 的共同祖先是 fd32eb4。WIP 的共同祖先是 f38189c，较 main 落后 1、领先 1。origin/* 是本地保存的远端跟踪引用。标签、归档引用、完整 SHA、工作树位置与原改动见本地保留的 baseline_manifest.json 与本地 Git 收据；公开逻辑摘要与哈希见 [本地内部登记摘要](local_internal_inventory_summary.md)。

| 分支 | 状态与已验收能力 | 未完成、故障与可复用部分 | 建议 |
|---|---|---|---|
| main | expanded 发布选择。Unified v1 与 Refiner v2 已封为研究候选 | 真实新图及新家具放行待证。复用已有网格与读图契约 | 维护正式基线 |
| research/03_placement_generator | 类别签名、确定性种子、受限生成与独立验证 | 原自交漏检和两类不可行；登记与运行入口由 04 补齐 | 保留历史，待兼容迁移后评审归档 |
| research/04_placement_baseline_eval | 03 的直接后继，增 CLI 和注册表。历史 8 次中 6 次标通过 | 自交口径在 R1-A 重验。复用登记、去重和测试 | 作为摆放历史基线 |
| fix/placement-self-intersection | 基于 04 的独立复验 | 保留原姿态收据与修复证据 | 维护到 R1-A 独立验收 |
| feat/video-guided-smplx-pilot | A1、M1、B1/B2 静态三图与稳定可选流程，历史同光学对照及异光学验证 | 多视角身份错配，真实/AI 图掩码及生成链未完成。复用相机与网格绑定、可选物理策略 | 维护 |
| feat/furniture-video-frames | 空家具轨迹、逐帧相机、渲染回执及本地视频交接 | 真生成视频和相机对齐需新验收。复用 CAD 投影、帧时钟和背景注册 | 维护，合并前跑独立交接 |
| exp/table-anchor-v1-1-metric | 单图接触与桌面锚点的几何监督、离线训练验证脚本 | 量测与弱监督到正式闭环仍待放行。复用 anchor_metric、CAD 表面与冻结评分边界 | 保留研究 |
| eval/p4-intent-scoring | 归档部位意图评分及资格检查 | 未采为正式输入。复用评分合同与隔离测试 | 冻结证据，待迁移后评审归档 |
| mainline/mv-recon-refiner | 粗摆输入与精修、下颌清理里程碑 | 与冻结 Refiner 实现重叠，需同夹具比对 | 保留里程碑，兼容性确认后评审归档 |
| wip/unreviewed-training-and-notes | 历史训练与备忘快照 | 已验收、可复跑及资产依赖需要继续核对 | 保留快照，不接默认入口 |

分支相对 main 的领先数依次为 0、3、4、4、11、7、61、14、13 与 1。追踪分支实时是否一致超出本地快照。
