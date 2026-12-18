---
id: azimuth/pipeline
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/pipeline/, src/azimuth/pipeline/README.md, src/azimuth/pipeline/SPEC.md]
---

# `pipeline` 模块规范（R3-C / R4-B.5）

父级导航见 [src/azimuth SPEC](../SPEC.md)；流程/输出契约见 [实验契约](../../../docs/contracts/experiment.md) 与 [推理指南](../../../docs/guides/inference.md)。

## 职责（Responsibility）

编排 optimized expanded 运行：`expanded_selection.validate_decision_binding` 校验 outcome/decision 身份与 expanded 选择；`expanded_selection.load_model` 拒绝非 expanded 模式并调用严格 checkpoint loader；`expanded_inference._runtime/build_refiner/encode_tokens/predict_case/run_expanded` 构造 body/chair/upper_encoder、感知 tokens、整身解码、精修与输出；`output.export/write_json` 保持历史 `pose.npz`/`mesh.npz`/`checks.json` 格式。

## 对外公开入口（Public Surface）

- `azimuth.pipeline.expanded_selection`：`validate_decision_binding(assets)`、`load_model(name, assets)`。
- `azimuth.pipeline.expanded_inference`：`run_expanded(case, destination, asset_root, manifest_path=None)`（返回 `(checks, name)`）、`encode_tokens`、`build_refiner`、`predict_case`、`_verification_contract`。
- `azimuth.pipeline.output`：`export(folder, body, q, t)`、`write_json(path, value)`。
- `cli` 是唯一命令行外壳；pipeline 接收显式案例/输出/资产/manifest 路径。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`adapters`、`camera`、`furniture`、`human`、`perception`、`reconstruction`、`refinement`、`verification`（依 `modules.json` 允许边）；标准库、NumPy、PyTorch。
- 禁止：`training`、`experiments`、历史 `outputs`/旧 `code/azimuth`、评分标签/参考姿态/黄金输出；不重做训练或实验调度；不复制算法实现，不吞并 `verification` 判定。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：三图案例目录、显式新输出目录、`asset_root` 与显式 manifest；资产由 `RuntimeAssets` fail-closed 解析；资产/输出路径分离，不读取当前工作目录猜测。R4-A 相机读取/特征经 `camera.io` 兼容入口委托共享 `camera.calibration`（legacy expanded 3 相机按 id 排序/16 维特征字节保持）。
- 输出：`pose.npz` 13 数组、`mesh.npz` 3 数组、`checks.json` 完整字段，返回 checks/name；退出码由 CLI 按 `collision_free` 产生（`0`/`2`），`seat_supported=false` 不单独改码。
- 不变量（最终 C5/C6）：每 run `torch.load` 恰为 3 次（expanded、upper_encoder、lower_encoder）；`FullBodyNet` 构造 1/forward 1；`UpperBodyNet` 构造 2/forward 2；`ArmPoseFusion` 构造 0/forward 0；`BodyModel` 1、`Refiner` 1；不保留实验开关/编号判断/重复重建实现；兼容旧 13 项与 compact 10 项 manifest 共用同一逻辑；R4-A 公共 camera/core 接入后最终与语义中间阶段仍与冻结 C0 `max_abs_diff=0`。
- 顺序：R4-B.5 起 `run_expanded` 在资产/模型构建前先通过 `load_case_camera_bundle` 验证案例相机契约与图片路径/内容，随后资产解析 → outcome/decision 绑定 → 模型/输入严格检查 → 运行时构建 → 感知 tokens（复用已验证绑定）→ 整身 forward/decode → refine → export/checks；禁止提前读取黄金/参考输出、非法图片读取或输出，严格比较不改变 RNG/输出。直接 `predict_case` 未提供 bundle 时自行验证，提供内部 bundle 时校验记录/绑定一致性。
- 验收：C0–C6 及迁移路径 8/8 最终与语义中间阶段 `max_abs_diff=0`；C5 legacy 与 C6 compact 同时与旧历史 A 输出精确；`negative_cases` 覆盖绑定/清单/路径错误。

## 关键取舍与已知边界（Decisions & Known Limits）

`source`/其他非 expanded 选择模式在本优化路径明确拒绝而非静默改道；默认正式入口仍是历史 `outputs/training/combined_motion_study/predict.py`，未切换。旧 13 项 manifest 兼容保留但最终计算只读显式清单，不依赖历史目录层级。见 [R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。
