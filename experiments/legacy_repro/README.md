# `experiments/legacy_repro` 历史实验符号复现子包（R3-D）

本子包只保存从历史下肢实验中**独立、无副作用、可静态核验**的纯符号与对应测试语义，不导入 `outputs/`、历史实验目录、`research/` 或 `training/`，不参与正式 `src/azimuth` 运行时，也不启动训练/优化器更新。

## 已迁移符号（R3-D 首批）

| 目标模块 | 符号 | 历史来源（只读原件） | 历史测试来源 |
| --- | --- | --- | --- |
| `support_vertical_study/vertical_loss.py` | `support_height_loss`、`HEIGHT_SCALE_M` | `outputs/training/support_vertical_study/vertical_loss.py` | `test_vertical_loss.py`（3 项） |
| `foot_gradient_study/gradient_components.py` | `SplitLower`、`lifted_leg_only`、`LEGS` | `outputs/training/foot_gradient_study/gradient_model.py` | `check_gradient.py`（2 项） |
| `support_margin_study/margin_components.py` | `margin_loss`、`planted_loss` | `outputs/training/support_margin_study/margin_model.py` | `check_margin.py`（2 项） |

保留原公式、张量形状、左右腿定义、单位、梯度传播与异常语义；历史原文件保持未修改。新测试见 [tests/regression/test_legacy_repro_losses.py](../../tests/regression/test_legacy_repro_losses.py)。完整登记与等价证据见 `configs/architecture/outputs_python_registry.json` 与 R3-D 本地审计目录。
