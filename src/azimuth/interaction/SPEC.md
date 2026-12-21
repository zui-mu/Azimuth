---
id: azimuth/interaction
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/interaction/]
---

# 交互声明

[父级](../SPEC.md) · [交互契约](../../../docs/contracts/interaction.md)

## 职责（Responsibility）

校验独立任务字节和其外部摘要，固定角色、目标、部位、来源和版本。

## 对外公开入口（Public Surface）

`intent.bind` 只输出不可变纯数据供 pipeline 传递。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

仅依赖 `azimuth.core.intent_record` 的纯数据契约及标准库。不接收姿态、顶点列表或自报结论，不生成姿态，不求解静力。

## 数据契约与不变量（Data Contract & Invariants）

`azimuth.intent/1` 固定人体、家具、表面资产哈希和全量关系。参考图只作评分，预测图只作假设。

## 关键取舍与已知边界（Decisions & Known Limits）

缺图时不从实测倒推任务。哈希只证明字节一致，完整授权需独立登记。

### R4-E.4 声明与判定边界

`intent.bind` 通过 `core.intent_record.declaration` 校验并返回 `BoundIntent`。冻结字节、独立摘要和四项资源身份，不传递可变解析结果或授权状态。
