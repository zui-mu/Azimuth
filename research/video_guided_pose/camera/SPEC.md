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

- `camera-assets` 消费固定版本的规划器输出，交付 `camera_track.json`、`empty_orbit.mp4`、无损源帧和 `scale_reference.png`。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- Azimuth 通过文件读取规划器路径。Blender、FFmpeg 与 FFprobe 通过显式本机路径运行。

## 数据契约与不变量（Data Contract & Invariants）

- 家具系到相机使用列向量，单位为米。像素从左上起，零畸变，逐帧绑定源帧哈希、实际 PTS 和时间基。
- 1280×720、24 fps、32 mm 固定焦距。空首帧和站姿尺度照共用同一宽景机位，五个停靠机位保留稳定 ID。
- Blender 回投误差至多 0.02 px，编码后 CAD 边缘偏差至多 2 px。
- 标准三视图研究可用与有人 RGB 一致的透视、材质和灯光渲染空桌背景。空桌渲染只读 CAD 和相机，不加载人体。

## 关键取舍与已知边界（Decisions & Known Limits）

- 编码诊断使用受控渲染的家具材质和无损源图。它独立于生成图配准。

### 批量空家具背景

三视图整身编译以 CAD 哈希及相机的 K、R、t、分辨率去重空家具 RGB，保留 Blender 校准及渲染回执。
同一机位可在同一 CAD 的多个底姿间复用。原人物 RGB 的相机和哈希仍按单姿验证。
