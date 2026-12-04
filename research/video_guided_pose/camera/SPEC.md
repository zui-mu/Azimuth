---
id: azimuth/research/video_guided_pose/camera
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/camera/]
---
# E2 标定相机素材

## 职责（Responsibility）

按 [研究入口](../SPEC.md) 和 E1 资产身份，渲染空家具运镜及同机位尺度照。

## 对外公开入口（Public Surface）

- `furniture-capture` 接受家具坐标系中的公制 Z-up OBJ，在空场景中环拍一圈，同一条片可复用到多次本地视频编辑。按实际渲染相机和编码后各帧的显示时间输出 `camera_track.json`。新入口直接在 Azimuth 中构造轨迹。默认纵向容纳地面以上 1.8 m 和家具全高，以较高者为准。该值是可调整的取景范围，不预设人物姿态。
- `camera-assets` 消费固定版本的规划器输出，交付 `camera_track.json`、`empty_orbit.mp4`、无损源帧和 `scale_reference.png`。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- Azimuth 通过文件读取规划器路径。Blender、FFmpeg 与 FFprobe 通过显式本机路径运行。

## 数据契约与不变量（Data Contract & Invariants）

- 家具系到相机使用列向量，单位为米。像素从左上起，零畸变，逐帧绑定源帧哈希、实际 PTS 和时间基。
- 1280×720、24 fps、32 mm 固定焦距。空首帧和站姿尺度照共用同一宽景机位，五个停靠机位保留稳定 ID。
- Blender 回投误差至多 0.02 px，编码后 CAD 边缘偏差至多 2 px。

## 关键取舍与已知边界（Decisions & Known Limits）

- 编码诊断使用受控渲染的家具材质和无损源图。它独立于生成图配准。
