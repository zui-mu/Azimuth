# 家具条件静态交互

节点 A 入口用于恢复两个 SMPL-X 体型、解析草图、重放独立验收器。模型资产显式提供。单图草图仍保留二维方向、语义区域以及左右与遮挡备选。开发见证素材与草图格式都在本包内。边界见 [规范](SPEC.md)。

## 本地运行

使用项目 Python 3.12，在 Azimuth 环境安装 [额外依赖](requirements.txt)。命令从 checkout 根运行。许可模型可以从原工作区绝对路径提供，审计目录使用新路径。

```powershell
$py = 'E:/Applications/Develop/conda/miniforge/envs/azimuth/python.exe'
$env:PYTHONPATH = "$(Resolve-Path code);$(Resolve-Path research);$env:AZIMUTH_DEPS"
$env:AZIMUTH_SMPLX_PATH = '<本机绝对路径>/SMPLX_NEUTRAL.npz'
& $py -B -m unittest discover -s research/interaction_generation/tests -v
& $py -B -m interaction_generation.development --smplx $env:AZIMUTH_SMPLX_PATH --output '<新审计目录>'
```

每个夹具记录独立原 CAD、原生轴角及形体档案、接触图、模型与几何哈希和判定。原网格使用 libigl AABB 查最近点和有限区域。三角面精确测试前使用同进程 Rtree 宽相位。许可人体的原始相交和姿态新增相交分别记录。

静态支撑使用重量归一化的摩擦锥与力矩约束。使用固定家具、分段人体重心近似和摩擦系数 0.5，每个声明承重组至少承受体重 1% 的法向力。接触窗口为 10 mm，要求至少三个点及区域采样的 15% 进入窗口，样本不足三个时要求全部进入。碰撞与接触窗口各自独立。

自然度首轮检查膝过伸、极端屈膝、头颈和腕部轴向旋转。它给出可解释的姿态反例读数。自然度与人体静力模型的总体有效性仍需后续验证。

[草图契约](interaction_sketch.schema.json) · [几何接口](geometry.py) · [独立验收](acceptance.py)

## 弱草图与冻结变体

从仓库根运行。节点 A 审计目录和许可人体模板使用绝对路径。为节点 B 使用新的输出目录。原 CAD、弱草图、目标体型和单例起点预算以锁文件为准。

```powershell
$nodeA = '<节点 A 的 node-a-locked 目录>'
$runDir = 'outputs/local_audit/<新的节点 B 目录>'
& $py -B -m interaction_generation.fixture_bank --base-dir $nodeA --output "$runDir/fixtures"
& $py -B -m interaction_generation.node_b lock --fixtures "$runDir/fixtures" --node-a $nodeA --smplx $env:AZIMUTH_SMPLX_PATH --lock "$runDir/locked-inputs.json"
& $py -B -m interaction_generation.node_b run --fixtures "$runDir/fixtures" --node-a $nodeA --smplx $env:AZIMUTH_SMPLX_PATH --lock "$runDir/locked-inputs.json" --output "$runDir/replay" --group all
```

求解入口接受许可模板与形体、原 CAD、单图观测、语义区域映射和视图二维轴。解析 IK 为有界阻尼 Gauss–Newton 提供起点。自由上肢下垂、肩肘舒适区以及二维肢段线索属于软目标。迭代中的 BVH 与肢段代理使用稀疏蒙皮。独立验收在起点结束时检查完整网格。合格初姿可以在候选退化时原样回退。结果记录起点数、候选拒绝原因、最终通过、原始网格和分阶段耗时。

表征能力、节点 A 硬约束保持和未见变体是不同实验。撑桌变体另外核查前倾、左右肘差和给定双掌最低承重后的力矩可行性。后者为估计静力分配。多视角视觉复核覆盖自由手臂、躯干、接触和家具腿。

返修回放复用旧节点 B 的夹具和锁文件。向 `node_b run` 传入 `--read-only-root` 指向旧节点 B 审计根，`--output` 指向新的审计目录。正式返修用 `--joint-folds --algorithm <返修源码锁>`。局部折痕例外只对弱草图候选生效，节点 A 保真回归依然走严格自交验收。

局部折痕分类只处理已验证的同侧肩部蒙皮过渡区。逐面对报告原始面和顶点编号、静息边路径及有限三角面的法向偏移。节点 B 收口另有 `--intrinsic-toes`，只适用于 SHA 校验一致且经单膝修正消融确认的近邻趾面对。超限趾面、左右脚相交、深部躯干相交及未经确认的对继续阻断。原 CAD 的精确碰撞与接触门槛保持封存口径。

收口基准使用同一源码锁分别跑严格口径、肩折痕口径、肩折痕与远端趾面口径。三者可使用 `--fast-acceptance`，在已确定失败且不进入稀疏重试的起点上记录自交未检查。原三角面求交、接受候选的完整检查及节点 A 保真口径持续独立。

## 多视角观察路由

为同一 `interaction_id` 提供每个视角各一份 `image_observation` JSON，`view_id` 必须唯一。输出目录会新建，包含标准草图 `observation.json` 及列出冲突、输入假设和分支来源的 `routing.json`。

```powershell
& $py -B -m interaction_generation.multiview --input front.json side.json rear.json --out '<新审计目录>/route'
```

接触或净空必须明确标出作用面。观察端也可提交定性的 `limb_semantics`。例如 `{"view_id":"side","segment":"right_palm","attribute":"usage","state":"free","visibility":"visible"}` 会与同一手掌扶桌或搭扶手的接触声明分路。屈曲和抬降语义用 `flexion`、`elevation`。遮挡或未知的接触不会添加求解约束。不同图像的方向各自保留，冲突判定使用接触和显式定性语义。

兼容分支可直接传入 `solve`。用 `SolverConfig(retreat_image_directions=True)` 开启逐视角针孔残差，`view_cameras` 提供完整的 `view_id → {K,R,t}` 映射，`view_axes` 为草图第一个视角的 `R[:2]`。未标定的输入可先单独完成语义路由。

## 自动家具表面解析

输入为可信米制的三角网格。默认 +Z 向上、+Y 向前，可传入 `--up` 与 `--forward`。地面默认为最低顶点沿朝上方向的坐标。对于悬空独立台板或已标定场景，显式传入 `--ground-m`。

```powershell
& $py -B -m interaction_generation.surface_parser furniture.obj --ground-m 0 --output '<新审计目录>/surfaces.json'
```

也可传入含 `vertices` 与 `faces` 数组的 NPZ。人体尺寸可用 `--stature-m`、`--hip-width-m`、`--palm-width-m`、`--reach-m` 指定。输出 `patches` 保留源三角面编号、边界边、逐面法向和采样净空，`regions` 与 `semantic_regions` 提供求解器映射。`floor` 映射到解析地面 `ground`。可用 `bind_surface_regions(vertices, faces, parsed)` 取得现有 `solve` 接收的 CAD 与语义区域映射。Node B 接口要求已注册的 +Z／+Y 坐标及地面 `z=0`。

闭合拓扑、几何诊断和初步功能语义是不同层次。遇到开边、非流形、相交或嵌套壳体时，解析器保留几何诊断并禁止绑定。语义来自人体尺寸、表面朝向、有效接触面积和采样净空，实际可达与承重仍由冻结求解器和验收器分别核查。
