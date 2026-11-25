---
id: azimuth/model
parent: azimuth
status: stable
owns: [model]
---

# 家具与人体资产

## 职责（Responsibility）

保存基本家具 CAD 的可共享定义，并提供本机授权人体模板、观测模型及 Blender 场景的资产边界。

## 对外公开入口（Public Surface）

- [硬椅描述](chair.json) 提供配准原点、座面、地面及碰撞部件。[椅子网格](chair.obj) 供查看与场景导入。
- 授权的本地 `smplx/SMPLX_NEUTRAL.npz` 由用户提供。冻结研究包可按自己的清单校验同一资产。
- Blender 场景、姿态样例及观察模型保存在本地。使用路径由各运行入口显式指定。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 资产只通过已知路径、已声明格式和适用许可流入 [项目代码](../code/SPEC.md) 与 [研究包](../research/SPEC.md)。
- Git 可见的家具文件和本机的许可模板、权重、生成网格分别遵循各自的分发规则。
- 读取 CAD 不能以其他案例的参考人体网格补足运行时输入。协议须记录家具来源与变换。

## 数据契约与不变量（Data Contract & Invariants）

- 家具轴采用坐者右侧、家具前方、向上，分别对应 `+X`、`+Y`、`+Z`。长度用米。
- 座面原点、碰撞盒范围及地面高度共同定义接触。家具系和相机的显式注册必须同源。
- 冻结人体形体和比例与 [根契约](../SPEC.md) 一致。许可模板的哈希、模型版本及自由度不能隐式漂移。

## 关键取舍与已知边界（Decisions & Known Limits）

- 现有共享 CAD 规范是受控样例。复杂家具的可交互面、可见锚点与配准证据需逐资产验证。
- CAD 严格几何验收给出已声明组件和部位的结果。可见动作与投影精度独立评分。
