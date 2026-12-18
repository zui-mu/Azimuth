# ADR-002：公共坐标、旋转与相机接口统一（R4-A）

## 状态

已接受并在 R4-A 实施（2026-12-16）；R4-B/R4-B.1 人体公共接口与定点修复已实施；R4-B.6.1 扩展单视图联合身份与可信视图集合（2026-12-18）；后续家具/验证等统一尚未实施。

## 背景

R3 完成后，`src/azimuth` expanded 运行时已可独立运行，但坐标/旋转/相机实现分散且存在历史差异：`code/azimuth/geometry.py` 的 `Camera.project` 返回像素而新 `project_joints` 返回归一化图像坐标；历史 `validate_camera` 对畸变仅查形状/有限性并把非零拒绝留给图像读取；Unified v1 限制 `K[0,1]` 而 expanded 16 维特征仅编码 `fx,fy,cx,cy`；旧加载器排序 vs 原案例记录顺序 vs Unified 显式顺序；相机契约文字写 `t` 为 3×1 而记录实际 `(3,)`；原生 `translation` 与家具系根位置语义不同；无效/负/零深度与近裁剪处理不一致；旧 `look_at` 在正上/正下视或 position==aim 时叉积退化；Unified `world_from_furniture` 与 expanded 家具系输入需区分；expanded 下肢裁剪包含固定椅子工作体积而非通用相机数学。

## 决策

1. `core` 拥有公共坐标帧、SI 单位换算、冻结 `MODEL_TO_CHAIR` 映射、`RigidTransform`（显式 from/to 系、inverse/compose/points/vectors/basis/homogeneous 校验）与旋转表示转换/组合/误差；保留 `core.math` 兼容导出与可微 `axis_angle_to_matrix` 操作顺序。
2. `camera` 拥有 `CameraModel`（完整 `K` 支持非零斜切、严格畸变拒绝）、像素/归一化投影（输出深度 Z 与有效掩码）、相机中心、像素射线、Z/range 反投影、严格/历史标定记录与图像绑定加载、16 维兼容特征与严格可表示性检查、退化安全 `look_at_camera`、世界→家具配准及通用裁剪/缩放内参与像素映射。
3. 历史/冻结实现 `code/azimuth`、Unified v1 `_core`、Geometry Refiner v2、`legacy/expanded/predict.py` 保持只读；新公共实现通过兼容适配层或实际新路径使用，不修改冻结算法/权重/阈值/默认入口。
4. 历史兼容行为（expanded 3 相机按 id 排序、畸变延迟拒绝、16 维特征字节、`project_joints` float32 安全深度与梯度、`crop_for_camera` 固定椅子工作区域策略）保留并显式标注；新严格接口拒绝不可表示斜切/畸变而非静默丢弃。
5. 独立几何正确性以只读 `synth_001` Blender 80 条投影参考（3 输入 + side 独立评分机位，12 关节 + 8 椅子角点）及合成夹具验证；门槛在实现前按实测条件冻结（float64 <0.001 px、float32 <0.01 px、原始 float32 外参正交/行列式残差 ≤1e-6、原始 roundtrip ≤1e-6 m、理想 float64 roundtrip ≤1e-10 m/rad）。
6. 实际接入 `src/azimuth` 现有相机读取/特征/投影/裁剪路径，并用 A/B/C 八例隔离回归证明最终与中间阶段 `max_abs_diff=0`、pose/mesh/checks/stdout/exit 精确一致。
7. R4-B.6.1 联合身份决策：`camera` 以可信加载器签发不可变 `CalibratedImage` 单视图快照（规范化 case root/图片相对路径、文件与解码 RGB 内容、宽高/格式、K/R/t/distortion/input_frame 与额外字段摘要；缺失 distortion/input_frame 与显式零/furniture 等价；有限 float64 精确值不舍入）和 `CalibratedViewSet` 显式有序集合身份；通用 camera 加载器保留任意合法多视角/显式重排/子集的新加载新身份，expanded 专用验证要求三相机/唯一 ID 与图像/按 id 排序/furniture/零畸变。消费入口只接受 loader 签发视图集合，拒绝裸 tuple/list、外部伪造内容、记录修改与旧新/跨案例混用，不使用布尔 `validated` 标志；合法重新标定通过修改 `cameras.json` 并重新加载产生新身份，旧快照不重读文件且不能与新记录混合。内容摘要只证明身份一致，不证明原始物理标定正确。

## 后果

- 正式 expanded 行为不变；新公共接口可供后续 R4-B 人体/家具/观测/重构及新工具复用。
- R4-B.6.1 以可信加载器联合快照与显式视图集合关闭相机-图像身份混用/expanded 集合绕过，并保留通用多视角与合法重标定边界；具体字段/规范化/调用契约由 [相机契约](../contracts/camera.md) 与 [观测契约](../contracts/observation.md) 唯一拥有。
- 差异与兼容策略记录在 R4-A 审计 `compatibility_differences.csv` 与 `docs/contracts/{coordinates,camera}.md`。
- 未迁移/冻结部分（三角化算法、Unified 275 例、Blender 适配、旧 code/azimuth）保持原状，登记为后续 R4/R5/R6/R7 事项；R4-A 不宣称完成这些工作。
