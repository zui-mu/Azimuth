# 分支与能力成熟度矩阵

本页按真实证据列出分支/路线的能力、成熟度与未来归属。结构化逐分支数据见本地审计 `branch_capabilities.csv`；不把仅有源码或单测通过认定为产品能力，不把工程接线成功认定为算法能力验证成功。

| 来源 / 路线 | 已实现能力 | 已验证能力（证据边界） | 未解决问题 | 成熟度 | 未来归属 |
| --- | --- | --- | --- | --- | --- |
| `main` / `expanded` | 正式三图推理入口、历史选择/权重 | 历史公开报告与选择文件；默认入口仍为 `expanded`；main 基线测试可跑 | 正式入口依赖历史 outputs/training；403 outputs Python 债务；新家具/新图放行待证 | 正式默认 | 长期主分支；R3 后迁入正式 pipeline/verification 等 |
| `main` / Unified v1 | 三图一次前向推理、冻结模型/线索缓存、中性模板 | 清单 55 项；275 例封装回放等价；历史留出指标（研究候选） | `_core` 冻结几何重复；冻结包与公共几何未对齐；新图/新家具未放行 | 冻结研究组件 | R4 逐例等价后按模块晋升 |
| `main` / Geometry Refiner v2 | 可选 CAD 精修、固定保护/回退 trace | 11 数组 + 5 决策字段对齐；R1-C 复验对齐 | 精修保护不等于最终全项通过；与公共 refinement 重复；非默认 | 冻结研究组件 | R4 迁移 refinement/verification 候选 |
| `fix/placement-self-intersection` (R1) | 自交区域修复、有限面接触模型、确定性生成器/优化器诊断 | R1-A 2/8；R1-B 0/8；R1-C 24 次 9,600 步 0/24；工程修复与测试通过；32 文件快照 | 算法未晋升；599 三角面/未注册区域/虚拟邻近/静力待 R4；原历史 6/8 全是初值直接通过、原优化器救回 0 | 几何/验证接口候选；生成器独立研究/暂停 | 验证器/有限面候选进入 verification/furniture/interaction；生成器留 research |
| `research/03_placement_generator` | 类别签名、确定性种子、受限生成 | 历史基线；已被 R1 修复分支取代验证 | 自交旧缺陷、两类不可行；不是从零生成 | 历史复现 / 暂停继续研究 | R4/R6 后归档评审 |
| `research/04_placement_baseline_eval` | CLI/注册表/历史基线评估 | 历史原始 6/8；R1-A 2/8、R1-B 0/8 | 历史注册表不能直接执行；旧计划/目标保留只读 | 历史复现 | 作为历史基线保留 |
| `feat/video-guided-smplx-pilot` | E1-E4、G0/G1、M1、B1/B2、A1/A2、L4/L5 研究实现与评估 | A1/M1/B1/B2 历史验收、Blender 回读、多视角/轮廓/接触研究证据 | 双向包依赖；`wholebody_eval` 混合推理/策略/评分；G1/M1 重复；真实/AI 掩码/生成链未完成 | 下一代重建主要来源；修复后可复用（部分尚未核验） | R4/R5 拆入 adapters/camera/human/perception/reconstruction/refinement |
| `feat/furniture-video-frames` | 空镜、逐帧相机、帧绑定、本地 MP4 交接 | 历史空镜/相机/帧时钟与本地交接证据 | 真生成视频与相机对齐待新验收 | 修复后可复用 / 独立研究实现 | adapters/camera + 素材输入；保留维护 |
| `exp/table-anchor-v1-1-metric` | 单图接触、桌面锚点监督、contact_readout、anchor_v11_* | 历史离线训练/验证与评分边界证据 | 量测与弱监督到正式闭环未放行；真实 AI/未知家具不足 | 独立研究实现 / 暂停继续研究 | interaction/perception/refinement 候选研究 |
| `eval/p4-intent-scoring` | 归档部位意图评分及资格检查 | 历史评分合同与隔离测试；未采为正式输入 | 需迁移与归档评审 | 历史复现 / 冻结证据 | experiments 归档 |
| `mainline/mv-recon-refiner` | 粗摆输入/精修/下颌清理里程碑 | 历史里程碑接口与证据 | 与冻结 Refiner 重叠，需同夹具比对 | 历史复现 | 兼容性确认后归档 |
| `wip/unreviewed-training-and-notes` | 历史训练与备忘快照 | 仅快照，未完整验收 | 可复跑/资产依赖需核对 | 尚未核验 | 保留快照，不接默认 |

## 产品能力判断边界

- **能运行** ≠ **测试通过** ≠ **物理指标合格** ≠ **具备泛化能力** ≠ **允许正式发布**。R1-C 的 24 次优化说明：工程接线与验证器可运行，但当前生成算法仍 0/24 合格，不能以工程通过替代算法晋升。
- 仅有单测或源码存在不构成产品能力；任何晋升都需满足 [晋升政策](promotion_policy.md) 的输入输出/身份/隔离/回归/资产追溯/失败回退要求。
- 当前 `main` 不包含其他研究分支的 capabilities；分支矩阵中“已验证”重述历史/既有证据，不代表 R2 新工作树重新完成了这些运行。
