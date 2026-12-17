# 后续目录迁移建议

本轮目录动作限于审计产物。逐文件建议见 [file_inventory.portable.csv](file_inventory.portable.csv)。

1. 先保护 expanded 与结果选择链，建立独立的配置和冻结工件清单。保留原命令，直到同输入和中间证据逐值或按登记容差一致。
2. 把核心数学、相机、SMPL-X、家具和接触计算分别放入 src/azimuth 的 core、camera、human、furniture、reconstruction 和 verification。冻结副本通过适配器接入，逐项比对公制坐标、dtype、阈值、碰撞与视角顺序。
3. 把 G1、M1、B1/B2 的观测与策略调度分别归入 perception、reconstruction、refinement、pipeline。Blender、视频采集与导出归入 adapters/camera，按稳定 CLI 交接。
4. 训练脚本进入 training，封存试验与独立评分进入 experiments，回归用例进入 tests，验证与运维脚本进入 scripts。outputs 只承载新数据产物。历史源码先保留兼容入口，再按 blob 与真实调用关系迁移。
5. 原 CAD、绑定人体、数据、模型权重及缓存使用各自的资产 ID，分别归属 assets、models、data、cache。授权资产继续保持本机引用。移除历史引用前先验证路径和哈希清单。
6. 只在已有八姿验证、R1-A 碰撞失败图、有限面和静力的专项边界均有稳定证据后，选择后续合并基线。全库物理迁移依赖 R1-B 单独验收。
