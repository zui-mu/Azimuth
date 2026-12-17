# 程序依赖与验证边界

箭头由调用方指向依赖。图记录各分支实际存在的入口。逐行链接和需要运行确认的引用见 [dependency_edges.portable.csv](dependency_edges.portable.csv)。

```mermaid
flowchart TD
    EXP["expanded predict.py"] --> STUDY["历史 run_study、模型装载、选择收据"]
    STUDY --> TRAIN["旧训练网络与三图数据模块"]
    STUDY --> CORE["code/azimuth 人体、CAD、相机、拟合"]
    U["Unified v1"] --> UC["包内冻结几何、DWPose、人体及权重"]
    REF["Geometry Refiner v2"] --> U
    REF --> CORE
    PL["Furniture Placement CLI"] --> GEN["生成、签名与独立验证"]
    GEN --> CORE
    WV["wholebody_eval infer"] --> G1["wholebody.compile_runtime / G1"]
    G1 --> UC
    G1 --> CORE
    G1 --> M1["M1 校准与轮廓仲裁"]
    M1 --> GC["geometry.coarse / 公共观测"]
    G1 --> GC
    WV --> B1["B1 / B2"]
    B1 --> CAD["本地内聚 CAD 内核"]
    WV --> MODEL["显式 full 模式的研究模型"]
    SCORE["独立评分入口"] --> PART["参考姿态、接触图、原物理收据"]
    BODY["Blender 资产回读"] --> CORE
    CAM["家具空镜 / 机位"] --> BODY
```

## 核对结果

| 问题 | 事实与验证等级 |
|---|---|
| 正式入口依赖历史目录 | 静态确认。readme 指向 combined_motion_study/predict.py。后者从 run_study 导入 Refiner 和模型装载函数，校验 decision 后采纳 outcome.recommended。迁移前要先建立同输入回放。 |
| 推理使用训练模块 | 静态确认。expanded 复用网络定义和训练目录中的工件。pilot 的 wholebody_eval 位于 training 包。baseline 模式执行粗摆与可选 B1/B2，full 模式单独读取研究权重。 |
| 评分标签 | 源码和已封存作业显示 pilot baseline 只接相机、RGB、空镜、CAD、模板与注册模型。评分模块另读参考及声明。历史脚本中存在评分和推理同文件的情况，逐条动态审计仍需要代表性运行。 |
| 双向依赖 | 在包层面，video_guided_pose 引入 calibrated_pose，后者引用其 geometry.coarse 和观测契约。载入方式避免了当前具体运行路径上的循环导入。核心 code 不依赖家具摆放。 |
| 几何重复 | 核心与 Unified v1 的冻结包内各有三角化、碰撞、人体和拟合。先做签名和数值差异比对，再逐项选择公共入口。 |
| 同次运行重复计算 | pilot 在 g1_data 写出 G1，再由 M1 的 solve 根据相同观测计算 Raw A 姿，候选 A2-T1 另做有意的校准三角化与拟合。先保留复现能力，再测可以合并的重复。 |
| 本机与其他工作树依赖 | 清单标记了硬编码路径、sys.path、子进程和动态导入的逐行证据。A1 原样 CLI 曾隔离旧工作树验收，部分研究评分器仍显式借用 interaction-generation 树。 |
| 导入执行风险 | 逐文件表记录可能产生副作用的顶层构造。信号用于复查，训练或写入是否发生应在受控进程确认。 |

CSV 的 static 表示静态解析得到的本地依赖。runtime verification required 包括别名、间接路径、子进程及归属不唯一者。相同 blob 的多个分支实例分别登记。
