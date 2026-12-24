# Azimuth 交互工作台

基于深度学习与约束搜索的人体家具交互姿态生成系统。仅供本机受信任用户。使用 Python 3.12，在课程根目录按 requirements.txt 和 docs/deployment.md 安装环境、准备授权的 standalone 资产和候选权重。不要把授权文件放入公开包。浏览器需要 WebGL，禁用时仍可看二维报告。无需 Node、CDN 或新环境。

```powershell
python -B gui.py --asset-root "完整部署目录" --blender "Blender安装目录/blender.exe"
```

资产就在当前部署根时可省略 --asset-root。Windows 双击“启动 Azimuth.cmd”使用 PATH 中的 python，也可事先设置 AZIMUTH_PYTHON 和 AZIMUTH_GUI_ASSETS。Blender 可在设置中单独选择。服务只监听 127.0.0.1，关闭浏览器不停止服务，请在终端 Ctrl+C 退出。缺模型时检查设置里的摘要与路径，修复后重新预检。不要将端口转发或导入来源不可信的文件。

## 11.2 本机配置

将 configs/local.example.json 复制为 configs/local.json，配置 python、assets、blender 为本机解释器、完整授权部署根、Blender 可执行文件的路径（推荐使用正斜杠）。port 为 0 自动分配，browser 为 true 自动打开。私有配置不进入 Git 或交付包。可双击启动 Azimuth.cmd。设置面板可临时选择 Blender。预检失败时按设置检查缺失项。右上角退出停止服务，取消只停止当前推理或导出，浏览器刷新可继续查看执行中的任务。

几何状态来自现有推理判定。PASS 表示五项完整且全部通过，FAIL 表示明确失败，NOT_EVALUATED 只用于明确未评价，INVALID 表示缺证据、结构错误或冲突。损坏的记录单独隔离。工作台不提供独立评分，完整物理认证仍为 NOT_CERTIFIED。历史索引不能覆盖推理身份。新记录的 completion.json 绑定模型、输入、运行标识和各结果文件。它检测本机文件误改或混放，不抵御整套文件一起伪造。旧版无完成凭据，核验可用证据后仅供只读查看，不补签或加入算法对比。

## 操作

1. 查看三视图。fresh_rest、fresh_lap、test_high 为基础示例，improve 展示接触优先，failure 保留碰撞，switch 仅在授权本机资产布局中可用。导入选择与 examples/cases/fresh_rest 同结构的目录和匹配的米制 furniture.json、furniture.obj。要求同一姿势三台标定针孔相机、无畸变，images 下三个不同 PNG，标定和配准均必需。单 PNG ≤5 MB，单边 ≤4096，其他文件各 ≤512 KB。只能处理课程扶手椅布局。
2. 默认 P3 共享视觉和 Local，A 与增强 B 分别预测和搜索。D300 单独对照。比较按钮按 A、D300、P3 串行重算。点击停止只终止本次子进程。切换方案只改变下一次运行，场景标题和检查面板标明当前结果。底栏是最近任务，日志有各段耗时。
3. 左键旋转、右键平移、滚轮缩放，拖分隔条或折叠面板。选择观察目标可适应人体、手、足或座面。多方案可选两路，碰撞仅按已知家具组件标色，不代表接触点。演示按钮可简化诊断。点击缩略图进入标定视角，关闭放大框后查看网格。对照和叠加共享视角。橙色独立首摆与最终分支精修前可能不同。左侧投影来自最终胜出分支。坐标米制，轴标随观察方向转动。
4. 决策按身体局部相交、环境、未满足手部语义条件数、投影残差依次从小到大，完全相同选 B。手部语义只展示搜索记录中有明确字段的侧，不能从 Gate 意图推出真实接触。计算栏 P3 显示双路合计，单路采用原始调用记录。技术成功、几何、独立评分、完整物理认证各自独立。几何失败仍可导出。
5. results/workbench 下按唯一编号存储。已核验新记录支持重启后打开报告、重复导出至 exports/记录号/新任务号，并打开最近通过回读的场景。每次导出独立保存，不覆盖推理原件。点击导出后等待独立回读。历史同输入对照使用同注册表各方案最近的本地成功记录，不作实时评分。不要手改历史文件。

## 源码交付

在课程根运行 python -B tools/build_delivery.py AzimuthCourse-source.zip，目标必须不存在。文件范围为 tools/delivery.txt，增加文件须人工审查后更新。构建使用标准库，不复制模型、训练数据、授权模板、switch、本地结果或历史实验目录。源码包本身不含推理资产。前端原生 JS、CSS、内联 SVG 与 WebGL，没有打包第三方 JS 或新增许可证。原依赖及许可遵循 requirements.txt 和部署说明，Blender 独立安装。
