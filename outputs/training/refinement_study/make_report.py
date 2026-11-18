"""Summarize the completed fixed comparison without selecting on assessment."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

stage=Path(__file__).resolve().parent
results=stage/'results'
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
roles={r:load(results/r/'summary.json') for r in ('validation','assessment','regression')}
assert all(r['complete'] for r in roles.values())
assert sum(r['case_count'] for r in roles.values()) == 84
assert all(row['status']=='ok' for r in roles.values() for case in r['cases'] for row in case['variants'].values())
variants=('raw','image_only','collision','contact')
labels={'raw':'原始网络预测','image_only':'图片拟合','collision':'图片＋避碰','contact':'图片＋避碰＋条件接触'}
assessment=roles['assessment']
table=['| 处理方式 | 13关节误差 mm | 网格误差 mm | 平均穿地 mm | 最大穿地 mm | 优于原始预测的组数 |',
       '|---|---:|---:|---:|---:|---:|']
for v in variants:
    a=assessment['aggregates'][v];m=a['all_case_mean']
    worst=max(r['variants'][v]['metrics']['ground_penetration_mm'] for r in assessment['cases'])
    table.append(f"| {labels[v]} | {m['mean_13_joint_mm']:.3f} | {m['mesh_mpvpe_mm']:.3f} | {m['ground_penetration_mm']:.3f} | {worst:.3f} | {a['cases_better_than_raw_13_joint']}/48 |")
reprojection=['| 处理方式 | 与检测点的误差 px | 与真实关节投影的误差 px | 椅子相交案例 |',
              '|---|---:|---:|---:|']
for v in variants:
    m=assessment['aggregates'][v]['all_case_mean']
    hits=sum(r['variants'][v]['metrics']['chair_intersecting_triangles']>0 or
             r['variants'][v]['metrics']['enclosed_chair_components_count']>0 for r in assessment['cases'])
    reprojection.append(f"| {labels[v]} | {m['detector_reprojection_px']:.3f} | {m['reference_reprojection_px']:.3f} | {hits}/48 |")
pose=load(stage/'camera_plan.json')['demo']['pose_id']
demo=load(results/'assessment'/f'{pose}__00'/'result.json')
demo_lines=[]
for v in variants:
    m=demo['variants'][v]['metrics']
    demo_lines.append(f"- {labels[v]}：13关节 {m['mean_13_joint_mm']:.3f} mm，网格 {m['mesh_mpvpe_mm']:.3f} mm，穿地 {m['ground_penetration_mm']:.3f} mm，椅子相交三角面 {m['chair_intersecting_triangles']}。")
lines=['## 冻结网络后的图片拟合与接触对照', '',
'2026-11-15 完成四组对照；没有更新网络权重。本轮保留144机位直接训练第4600步的模型，比较原始输出、图片拟合、图片＋避碰、图片＋避碰＋条件接触。每组仍是同一组三张图片、相机标定和初始姿态。', '',
'24组验证输入先运行并锁定设置，48组全新机位输入用于评估，12组旧机位输入用于回归。全部来自同样6个已知动作、同一中性体型和椅子；新评估的24台相机与之前训练、验证、评估及诊断机位均分离。246张不同图片均核验来源。此处48组不是48个独立动作，上一轮29.93 mm使用不同机位，不能直接与本表当作同一对照。', '',
'[冻结机位方案](outputs/training/refinement_study/camera_plan.json) · [完整评估](outputs/training/refinement_study/results/assessment/summary.json)', '',
*table, '',
'关节误差包含骨盆，共13个关节，未做刚体对齐；另外保留12肢体关节和骨盆单项。网格误差按相同拓扑逐顶点比较。失败结果显式回退原始预测并保留在总体均值，另存成功子集和各指标有效数量。全部84组的四个分支均产生有限且位于输入相机前方的输出；计算成功不代表动作准确。', '',
*reprojection, '',
'像素指标使用原始256×192标定尺寸。第一列误差对照MediaPipe的检测点，第二列对照合成模型真实内部关节的投影；检测点不是标准答案，也存在解剖位置定义差异。降低第一项不能代替降低第二项或三维误差。', '',
'结果不支持把当前精修方式替换为默认输出。网络给出的初值有时较准，现有图像观察/拟合反而使其偏离参考；相对仅图片拟合，避碰和接触分支降低了穿地，但没有同步保证姿态准确。条件接触的平均穿地仍高于原始网络，精修后也仍有椅子相交。保留原始模型作为默认，四组结果均供检查。没有根据新评估结果更换权重、修改约束或筛除难例。', '',
'[48组逐例对照图](outputs/training/refinement_study/results/assessment_comparison.png)显示接触精修只在12/48组改善关节误差，其余36组更差。预先指定的演示恰好属于改善案例，因此不能只看演示判断总体效果。', '',
'验证集的独立诊断中，864个身体关节观测槽有524个通过可见度门限，288个关节/三视图组合中187个能三角化。检测点与SMPL-X内部关节投影的平均差为4.28px（包括定义差异）；每一种精修在24/24组都降低对检测点的残差，但20/24组的真实13关节误差升高。这种关联提示需要检查观察误差、几何条件及优化约束，不能把所有偏差归因于单一检测器。[事后最差验证案例诊断](outputs/training/refinement_study/validation_diagnostic.png) · [诊断数据](outputs/training/refinement_study/validation_diagnostic.json)', '',
'实现复用现有MediaPipe Lite检测、三角化及SMPL-X优化。三种精修各自从同一个原始预测开始，不串联优化。接触开关从初始网格冻结：座面候选必须位于椅面范围且距离≤30mm；脚跟/前掌须接近地面且至少两视角的踝关节估计也支持接触。缺失或矛盾证据关闭相应接触项，避碰与地面约束保持开启。该规则是保守启用条件，不是训练出的接触识别器；碰撞优化项按顶点采样，最终另做三角面相交与包围检查，因此不能声称绝对不穿模。', '',
'参考姿态仅在四个分支输出后用于评分；代码、权重、标定、图片、参考文件和缓存输出均有哈希校验。报告内计时为各分支预测/优化及导出阶段，不包含共享检测、初始化和评分，不是端到端延迟。', '',
'实验前固定的演示为 seated_016，输入 view_021 / view_103 / extra_0602；它是单例，不代表总体均值：', '',
*demo_lines, '',
'[五组正侧面对照](outputs/training/refinement_study/results/demo/comparison.png) · [原始预测场景](outputs/training/refinement_study/results/demo/raw.blend) · [条件接触场景](outputs/training/refinement_study/results/demo/contact.blend)', '',
'全部90项测试通过。独立审查指出的来源校验、正深度校验和空指标分母问题已用失败→通过测试修复。第一次验证输出另行保留；修复未改优化权重、机位、接触门限或学习模型。Blender场景保存后重开，核对网格顶点、拓扑与原椅子几何。', '',
'复跑时在项目code目录安装既有requirements.txt及PyTorch，使用新目录保存结果；按顺序执行：', '',
'```powershell',
"$common=@('--project','..','--plan','..\\outputs\\training\\refinement_study\\camera_plan.json','--output','..\\outputs\\training\\refinement_replay')",
'python -m azimuth.training.refinement_study @common --role validation',
'python -m azimuth.training.refinement_study @common --role assessment',
'python -m azimuth.training.refinement_study @common --role regression','```','',
'本机缺失的MediaPipe0.10.33装在独立实验deps目录，通过--extra-deps传入并追加到现有搜索路径，保留NumPy2.3.5/Pillow13.0.0/Torch2.15.0 CPU。源码或输入变化时缓存复用会被拒绝，需使用新输出目录。', '',
'本轮完成的是精修对照，没有进行新的神经网络训练。后续应先提高图像观察与SMPL-X关节定义的一致性、避免不可靠视角拉偏姿态，再比较网格/图像监督的训练；未见动作、真实照片、其他体型家具及未知相机仍待验证。','']
(stage/'readme_append.md').write_text('\n'.join(lines),encoding='utf-8')
summary={'status':'complete','date':'2026-11-15','network_updates':0,'default_retained':'raw',
         'default_weights':'outputs/training/camera_expansion_study/results/direct/weights.pt',
         'role_case_counts':{r:roles[r]['case_count'] for r in roles},
         'assessment':{v:assessment['aggregates'][v] for v in variants},
         'demo':{v:demo['variants'][v]['metrics'] for v in variants},
         'limits':'Known six synthetic poses only; fitted image measurements are imperfect; residual collision remains.'}
(stage/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

font=lambda size:ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)
canvas=Image.new('RGB',(1560,850),'#181d23');draw=ImageDraw.Draw(canvas)
draw.text((18,15),'Frozen network + geometric refinement | one predeclared example',font=font(25),fill='#edf0f3')
draw.text((18,51),f'{pose} | view_021 + view_103 + extra_0602 | same render bounds and cameras',font=font(17),fill='#b5c2d0')
draw.text((18,78),'Single-example errors below; compare the separate 48-case assessment for overall performance.',font=font(16),fill='#b5c2d0')
names=('reference',*variants)
titles=('Reference','A: Network','B: Image fit','C: + Collision','D: + Gated contact')
for i,(name,title) in enumerate(zip(names,titles)):
    x=12+i*310
    draw.text((x,113),title,font=font(21),fill='#edf0f3')
    if name=='reference':label='Synthetic reference'
    else:label=f"13 joints: {demo['variants'][name]['metrics']['mean_13_joint_mm']:.2f} mm"
    draw.text((x,143),label,font=font(17),fill='#b5c2d0')
    for j,view in enumerate(('front','side')):
        y=188+j*324
        draw.text((x,y-23),view.capitalize(),font=font(16),fill='#b5c2d0')
        im=Image.open(results/'demo'/f'{name}_{view}.png').convert('RGB').resize((300,300),Image.Resampling.LANCZOS)
        canvas.paste(im,(x,y))
draw.text((18,826),'Experimental outputs are retained as measured. Refinement is not automatically accepted as the better reconstruction.',font=font(16),fill='#b5c2d0')
canvas.save(results/'demo/comparison.png')
print(json.dumps({r:{v:roles[r]['aggregates'][v]['all_case_mean']['mean_13_joint_mm'] for v in variants} for r in roles}))
