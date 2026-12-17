# 已知问题与优先级

| 优先级 | 问题 | 证据与处置 |
|---|---|---|
| P0 | 家具摆放自交把蒙皮关节列当作顶点 ID，空区域按零相交 | code/azimuth/collision.py 与 research/furniture_placement/verifier.py。原注册表八姿由 R1-A 成对重验。 |
| P0 | 兼容发布入口放在历史 outputs 下，模型入口与训练模块相连 | combined_motion_study 的 predict、run_study、outcome 和 decision。先固定输入与依赖快照。 |
| P1 | 自交区域只接受三个顶点归属相同的面，且只检查注册区域对 | before_region_coverage.csv、after_region_coverage.csv 和 R1-A 报告。覆盖边界另计。 |
| P1 | 接触规则依赖盒或有限接触代理，Furniture Placement 也未验证静力 | 家具摆放 SPEC 与历史手触椅背失败报告。有限面接触留待 R1-B。 |
| P1 | 几何、前向和校准序列存在重复，研究包双向引用 | module_dependencies.md 与逐文件调用证据。稳定接口与复现契约先于合并。 |
| P1 | 本地依赖、许可素材与历史实验路径需要显式配置 | asset_inventory.json、dependency_edges.portable.csv 与 [本地内部登记摘要](local_internal_inventory_summary.md)。UI 和运行收据各自核对。 |
| P2 | 分支里有重复实验、模块动态导入、可疑顶层操作和无人直接调用的文件 | file_inventory.portable.csv 与 Git blob 对照。无静态引用归入待核验。 |
| P2 | 真实/AI 三图、遮挡身份一致、外部掩码及上游动态视角仍有失败与缺证 | A1、左右护栏、动态瞄点独立归档。按各自协议保留结果。 |
