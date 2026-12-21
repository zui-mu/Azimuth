# `training/` 目录规范

## 职责

训练程序、模型训练循环、数据迭代、检查点保存与候选生成；可复用正式计算接口；不得被正式运行时反向依赖。

## 归属与限制

- dataset 绑定训练资产和监督，sampling 生成索引，losses 组合可微目标，loop 只向调用方返回内存候选。使用 Python 3.12，在仓库根将 src 加入 PYTHONPATH。新进程先设置 torch.set_num_threads(4) 和 torch.set_num_interop_threads(1)，再迭代 training.loop.run(project, arm)。project 为物理项目根，arm 为 control 或 expanded。默认执行一个批次的反传，不更新参数。
- 相关契约与指南：[docs/contracts/experiment.md](../docs/contracts/experiment.md)、[模块地图](../docs/architecture/module_map.md)、[依赖规则](../docs/architecture/dependencies.md)、[迁移路线](../docs/migration/overview.md)。
- 本目录不允许存放本机绝对路径、密钥或未登记的大文件；许可资产、权重与缓存按 [资产准备指南](../docs/guides/asset_preparation.md) 管理。

Expanded 的数据与梯度归 training，候选选择和留出复核归 experiments，正式晋升单独授权。见[训练与选择契约](../docs/contracts/expanded_training.md)。
