# Course-11 推荐入口
运行 demo.py 默认 P3。仲裁 A 与 B，依次比较 body、environment、missing、px，同分取 B。D300 只作单候选对照。安装版按可信索引自动校验，无需设置历史目录或摘要环境变量。以下保留原开发命令。

# 课程候选与复现

在 AzimuthCourse 下使用 Python 3.12，按 README 准备授权人体、检测器及项目资产。默认入口不带 --candidate，沿用打包权重和 legacy。显式选择的研究比较统一使用 obstacle_v5。输入是三张标定 RGB、cameras.json、registration.json 与同坐标家具描述。只支持契约中的课程座椅。Blender 另需描述同目录的 furniture.obj（18 个有序盒组件，144 顶点、108 四边面，米、座面 z=0、地面 z=-0.45）及授权骨架。

```powershell
python -B main.py --verify-only
$env:AZIMUTH_MODEL_BUNDLE_SHA256='b48c0892e1e2a6f78a6053b0e354a26d77d69638a1523c0b3aa379948cb4b8a2'
$env:AZIMUTH_DECODER_RECEIPT_SHA256='1096d63c0ec21d8dc3cda203358692076ae1843ed11e3414771c2fd154b1abe5'
python -B main.py --candidate P3 --case fresh_rest --export-blender
python -B main.py --candidate D300 --views $views --furniture $cad --output $newOutput
```

自定义输入时将三个变量设为三图目录、家具 JSON 和不存在的项目内输出目录。已有输出可用 --export-result 指向结果目录，需保留原始三图和 CAD。禁止混用候选和手工权重、其他求解策略或 demo-all。--verify-only 核验打包路径，研究候选加载时另核验。缺少本地研究资产会失败。部署时按 configs/course_candidates.json 相对于项目根的路径清单准备 bundle、四个文件及 Decoder 同级 acceptance.json，按需准备替换头。研究组合当前需要项目开发布局，Git 单独检出不含这些文件。

| 名称 | 权重及使用范围 |
|---|---|
| original | 打包 Local540、Regression900、Gate240、Decoder30，用于对照 |
| A | 8.3.1 真实复现四模型，开发比较的原始基准 |
| B | A 的上肢回归头替换为9T正式1200步 |
| B1000 | 9T历史中间检查点，诊断 |
| C200 | B1000继续训练，旧教师保持，诊断 |
| D300 | B1000继续训练，旧教师保持及可微躯干间隙，单路研究候选 |
| P3 | A+B 共用视觉和主干，各自经 IK 与约束搜索，按身体相交、环境、缺失接触、重投影排序，平分取 B |

P3 的 run.json.candidate 分别保存两阶段独立比较，result.npz 的 v1 和 refined 始终展示最终胜出路线的首末状态。旧调用摘要对应胜出分支。candidate.cost 分开记录 shared、branch_A、branch_B、selected_branch、total。共享主干一次，两个分支的上肢搜索试解 ik 与条件 Decoder 调用分别计数。总进程时间从外部计，refine_s 和 arbitration_s 均为秒。

使用 azimuth.stages.load_stage(run_dir, stage) 获取 pre_selected、post_selected_before 或 post_selected。切换时额外写入带摘要的 pre_selected.npz，旧结果缺独立首摆时拒读。experiments.ablation.acceptance 提供隔离评分、谱系核查和分母判定。课程 strict 须在独立评分端计算。软件运行成功不保证交互正确。

## 证据与职责
9D 的 data_generation 负责参数家具、动作、标定图与视觉线索。training 负责数据隔离、损失、真实更新预算和评价。experiments/ablation、transfer、selection、retention 分别保留消融、迁移、历史选权、保持及几何训练。其 run.md 和协议保留在各自项目实验目录。禁止将实验入口导入推理。训练曾用531条旧输入和180条新增输入，历史初始化仍有隔离家族暴露。36原始、18补拍、54新输入共108条公开开发，只有54个独立姿态。P3 精修84条、D300 81条、A 52条，均非独立测试成绩。未改变正式权重。
