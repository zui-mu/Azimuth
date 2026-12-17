---
id: azimuth/code/tests
parent: azimuth/code
status: stable
owns: [code/tests]
---

# 项目测试

## 职责（Responsibility）

覆盖核心坐标、人体网格、几何、训练通路和研究入口的可复跑契约，提供局部回归与模块边界核验。

## 对外公开入口（Public Surface）

- 摆放专项覆盖有限面方向、接触集合、镜像、原生平移与家具系映射。分别断言接触子结果和整姿验收。生成回归覆盖无参考输入隔离、计划版本、随机状态、有限面梯度、正负结果和独立复验。

- 在仓库根目录将 `code` 和 `research` 加入 Python 模块搜索路径，运行 `python -m unittest discover -s code/tests`。
- 修改特定功能时可指定对应测试文件。规范图检查见 [code](../SPEC.md)。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 依赖标准库 `unittest`、受测模块入口与必要的构造样本。
- 使用独立临时输出。通过已声明依赖调用研究包时载入其公共入口。
- 已授权的资产核验执行只读读入。受保护实验分区与真实部署发布路径由其各自运行协议管理。

## 数据契约与不变量（Data Contract & Invariants）

- 测试采用明确数组形状、坐标单位、容差、seed 或逐元素一致性条件。
- 评价脚本可读真值；生产推理测试传递模型允许的输入。
- 许可资产缺失和数值核验失败保留不同状态，复跑报告应说明分母与实际覆盖。

## 关键取舍与已知边界（Decisions & Known Limits）

- 单测验收可复用功能或边界。候选通过大规模指标仍需独立案例与封存运行证据。
- 代码和规范以同一变更同步演进，要求到 [根工作规范](../../AGENTS.md) 查看。
