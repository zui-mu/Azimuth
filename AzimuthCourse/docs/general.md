# 通用三图重建操作与算法

## 运行

Windows 采用 Python 3.12，执行 python -m pip install -r requirements-general.txt。需要 CPU 版 PyTorch、OpenCV DNN、NumPy、Pillow、SciPy、libigl 和 rtree。已有依赖可用 PYTHONPATH 指向本地安装目录。将 configs/general_assets.json 登记的四份资产按 course_path 放在显式资产根，或在资产根用 asset_manifest.json 将文件名逐项映射到本机文件，运行仍核验摘要。不要分发许可模型。导出另需 Blender 和 configs/assets_manifest.json 中绑定的 authoring_rig.blend。旧专项另需其原有独立资产。源码包不含上述权重。

~~~powershell
python -B main.py --pipeline general --case .\examples\general\standing --asset-root .\runtime-assets --output .\results\stand-01
python -B main.py --pipeline general --case .\examples\general\standing --asset-root .\runtime-assets --export-general .\results\stand-01 --output .\results\blend-01 --blender .\blender.exe
~~~

第二条将 Blender 路径改为实际可执行文件。输出目录须全新。--calibrator off 只拟合原始分支，--contour off 忽略全部空镜，--geometry-correction off 只做检查。默认保存阶段和跟踪。--ablate 增算 T0 至 T3 和 C1 至 C3。工作台用法见 workbench.md。

## job.json 和结果

rgb 是三条路径，cameras 是同序的三个对象，每项含 id、width、height、K[3,3]、R[3,3]、t[3]，CV 透视投影 Xc=R Xw+t，米，去畸变、零斜切。cad 为场景系三角网格，floor_z_m 为家具系地面高度，world_from_furniture 是家具到场景的齐次平移矩阵。当前拒绝旋转登记。surfaces 可省，提供时核验 mesh_sha256 和翻面索引。empty_rgb 可省，使用时必须三张逐相机同景空镜。由提供者保证登记正确，软件无法从颜色断定同一相机。rgb_sha256、cad_sha256、empty_sha256、surface_sha256 可附带核验。不要向任务放入答案。图像路径可相对 job.json。仅支持一个目标人和冻结的中性模板。

observations 存原图和工作像素及选点，skeleton 存世界系三角点与布尔支持集。reconstruction 存世界系人体、初始根姿态收据、损失、候选、选支。geometry 存碰撞见证及拒绝理由。final/pose.npz 含家具系关节和顶点、原生 55×3 轴角 pose（弧度）、原生 translation（米）；final/mesh.npz 含 faces。run.json 记录输入与模型身份。物理状态 NOT_CERTIFIED。骨架线为肩肘腕、髋膝踝及躯干连接，未检查静力。

## 计算方法及边界

YOLOX 框人，DWPose 在框内读二维关键点。按关节身份取 5 至 16 号点。按两轴焦距缩至参考工作像素。三角化最小夹角 2.5°，内点窗 9 工作像素。双侧骨段偏差超过 20% 或缺测时复查肘腕或膝踝对应。固定近端锚点，候选比较重投影、置信度、有效支持、正深度、视差、骨长、链一致性和身份改动。收益须超过 1.35，领先超过 0.24。单侧不足两路时不借用对侧补齐。CAD 遮挡用于可靠度。两视角一致性错误和肩髋整体翻转仍可能漏检。

H0 水平转向，H1 肩髋坐标系，H2 加权刚体旋转，H3 髋横轴。候选各作最多12步根旋转与平移优化，再对胜出者最多80步整身求解。根平移来自前向关节偏差，不能当作骨盆。3D 残差除30 mm，平方后用 x/(1+x/4) 抑制极端值。0.78 倍像素项加 30 倍三维项、姿态与位移先验和膝限位。轮廓按4次刷新、每次最多25步。原始与校准分支独立拟合。默认策略在纯三图上比较共同观测、另两视图预测误差、三维一致性、骨段、覆盖、先验和穿模。校准代价须低至少0.03。两视图复投检查不等同于将整个网络重新按两张图运行。暖色素模空镜差分有合格视角时改用可见 IoU 选支。局部护栏拒绝新严格自交、接近丢失、几何加深及动作漂移。现场读数无法证明接触或承重。

公开开发数据有训练重叠。本版适合展示多动作骨架恢复，复杂遮挡和接触不能保证。原专项更适合已登记的标准扶手椅坐姿。

## 实验选项 CP2 优先与几何保护

在课程根目录执行下例。输出目录须尚不存在。省略 selection-policy 保持旧策略。

~~~powershell
python -B main.py --pipeline general --case .\examples\general\standing --asset-root .\runtime-assets --contour off --selection-policy cp2_guarded_v1 --output .\results\standing-cp2
~~~

纯三图时 T4 使用原始观测，C3 使用 CP2 位置、可靠度与保护三角化。两者同髋权。先比较有效性、支持、骨段、躯干、限位、跨区自交和环境风险。没有反证才选 C3。单个候选失效时保留唯一可用者，两者失效则报错。相邻皮肤区域在屈曲时也会相交，可能挡掉动作更好的候选。选支未使用参考人体。原始代价仅作诊断。该开关未满足公开开发集的中位误差下降要求，保留用于实验。

用 reconstruction/candidate_selection.json 查看 actual_policy、selected_stage、risks 和 guard_reasons。--ablate 还保存旧版 T4/C4 的 legacy_T5、旧代价在 T4/C3 上的 legacy_T4_C3。T5 是纯图结果。空镜增强生效时 T6 仍由原 T4/C4 轮廓分支决定。T7 执行可选局部纠偏，最终交给 final 与导出。--geometry-correction off 关闭纠偏，--calibrator off 关闭网络。环境通过仅涵盖地面与 CAD，不能推导出人体无自交或静力合格。

### 实验选项 cp2_recovery_v2

通用模式显式选择“CP2 空间纠偏 · 实验”，或在三图命令附加
`--selection-policy cp2_recovery_v2 --contour off`。旧默认不变。
先看 T4、C2、C3 的原始拟合，再查看“纠偏前”和最终人体。
只对轻微穿地尝试不超过 10 mm 的竖直上移，每个候选独立复验。
几何纠偏关闭时仍可选择网络候选。关闭校准时无网络候选。
可用空镜增强仍走原轮廓仲裁。查看 reconstruction/candidate_selection.json
的 recovery 和 decision，区分候选被拒和位移被拒。UNCERTAIN 表示仍有
无法解释的相交，不能作为完整物理通过证明。输出保留原有家具系 NPZ。

## 通用重建 1.3 多视角证据选择实验

在原 general 命令后添加 --contour off --selection-policy cp2_evidence_v3。该选项使用 T4、C2、C3 各自纠偏后的有效版本，保留原始选项 legacy。--geometry-correction off 禁止上移。关闭校准进入 raw_only。可用空镜沿用 legacy_contour。decision 内 common 为工作像素，chains 为原始射线分配复核，estimated 表示无法用双视角确认。判据不保证左右正确或完整物理通过。
