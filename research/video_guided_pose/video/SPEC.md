---
id: azimuth/research/video_guided_pose/video
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/video/]
---

# E4 本地视频导入

## 职责（Responsibility）

按 [研究入口](../SPEC.md) 绑定含人视频、原空片、相机和素材来源，保留原始码流与解码证据。

## 对外公开入口（Public Surface）

- `furniture-select` 读取空片、相机与返回 MP4，以各视频首个显示时间为零点，在实际 PTS 中查找完全相同的相对时刻。等长、不同恒定帧率可共享部分时刻；裁切、重定时和缺乏视觉证据须独立处理。按冻结人体观测、留边和视角差筛帧，并记录未遮挡家具轮廓在像面上的误差。验证不足时输出原因和实际可用数量。像面检验的范围限于可见家具，人体是否保持同姿态另行核验。 源轨迹与空片均须与交接清单中的 SHA-256 一致；历史 E2 配对素材可用原配对清单锁定这两份文件。
- `video-kit` 生成本地手工交接包。
- `video-import` 生成 `proposal.json`、时轴核验和复核图。显式绑定的配对渲染可复用 G1。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 本地 FFprobe 和 OpenCV 解码。外部服务调用与生成由独立授权管理。
- 拟合只读取通过身份核对的四个视角。第五视角用于评分和复查。

## 数据契约与不变量（Data Contract & Invariants）

- 文件按 SHA-256 锁定。合成原片须由渲染收据证明同相机、同画幅、同 PTS 对应。
- 手工或库存原片必须登记实际引用方式。未知裁切、重定时和镜像保持待验证。
- 记录真实视频没有的真值指标为不适用。台面接触、自交和物理结论使用各自的证据。

## 关键取舍与已知边界（Decisions & Known Limits）

- 合成含人视频可验证接口和固定 G1。手工或库存视频在独立家具相机核验后方可进入 G1。
