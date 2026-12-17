# 入口与受保护回归

| 系统 | 入口 | 需要保护的输入和输出 | 证据 |
|---|---|---|---|
| expanded | outputs/training/combined_motion_study/predict.py | 标定三图；outcome、decision、推荐权重；姿态与接触判断 | RUNTIME_RELEASE |
| Unified v1 | python -B -m unified_v1 --verify-only；三图 CLI | 包清单、四份项目权重、两份外部 ONNX、中性模板；三图运行 | UNIFIED_MANIFEST |
| Geometry Refiner v2 | python -B -m geometry_refiner --views … --furniture … --output … --trace … | 11 数组和非时序决策，输入保留冻结案例 | REFINER_E1 |
| Furniture Placement | python -B -m furniture_placement --report 新目录 | CAD 盒、有限区域、限位、中性人体、注册姿态；验证和去重 | PLACEMENT_V1 |
| A1 | python -B -m video_guided_pose.training.wholebody_eval infer job.json - 新目录 --output-stage baseline --pose-policy m1 --physics-policy b1_b2 | 三图和匹配空镜、K/R/t、SMPL-X、CAD、原生原姿与分层网格收据 | A1_OFFLINE |
| M1 / B1 / B2 | A1 CLI 的 pose-policy 和 physics-policy | Raw A、M1、B1、B2 输出和冻结回退顺序 | A1_OFFLINE |
| G1 | video_guided_pose.geometry.coarse.fit_calibrated | 观测、相机、模板；三角化支持和初姿 | A1_OFFLINE |
| Blender | video_guided_pose asset-roundtrip / asset-verify | 55 关节、10475 顶点、骨架可编辑和姿态回读 | E1_ASSET |
| 家具空镜与视频 | video_guided_pose furniture-capture / camera-assets 与 video 交接 | 逐帧相机、RGB、PTS、轨迹和原文件哈希 | VIDEO_FRAMES |
| 单图接触研究 | interaction_generation.anchor_v11_* 和 anchor_perception_* | 公制 CAD、冻结人体、独立接触评分 | CONTACT_RESEARCH |

证据 ID 通过本地保留的 baseline_manifest.json 和 experiment_registry.json 定位；公开逻辑摘要与哈希见 [本地内部登记摘要](local_internal_inventory_summary.md)。A1 与视频历史验收不作为当前分支代码的新实测结论。
