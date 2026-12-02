# P9S 语义一致性审计

P9S 以 `d4f1e81` 为源码基线，封存于 `outputs/local_audit/semantic-consistency-audit-20261202T070454Z/`。P9A 封存协议 SHA-256 为 `0314c687661138965e693f201a2f283a9903e87afc32a3256c5573b6c031592b`。七姿来自一张四腿桌和两个体型，含 P6C 两个正例、P6F 两个基线和三个 `P8A_fixed` 反事实。本页比例仅描述该样本。

## 核心结论

- **接触语义。** P9A v1 的 `0–2 mm` 掌部窗用于优化。两个 P6C 冻结正例的四掌在该窗均有零顶点命中，连续裁切面积均为 `0.00 cm²`。P6C 中性右掌最近点为 `2.795 mm`。四掌均满足冻结 D1 的 `≤10 mm` 距离和 `≥15%` 顶点覆盖要求。`P8A_fixed` 的 P6C 中性左掌仅命中 `18/21` 个所需点，冻结 LP 因缺该承重组而拒收。优化目标应考虑覆盖率，交付以冻结证书与独立意图为准。
- **穿模代理。** `solver_core` 的左右大腿胶囊对 `[6,7]` 在 `4/4` 个原网格自交干净姿态上误报。`178/205` 个冻结阻断面对落在 22 对胶囊覆盖之外，含口颌、相邻臂段、足远端和髋腿折叠，最深 `9.578 mm`。扩域 2 mm SDF 整姿漏报 `0/1`，Wilson 95% 区间 `0–79.3%`。唯一阳性仅两个内点，整姿一致掩盖局部面对分辨能力。
- **支撑静力。** 冻结地面门查全身最低皮肤点。P6F 中性四个接触与 LP 全过，最低点 `−0.023 mm` 仍触发地面门。侧板椅的旧座面面积读数为 `0.00 cm²`，冻结 LP 的座部最低载荷仍超过 `45%`。面积、地面与静力分别出账。
- **意图口径。** 固定朝向与冻结躯干前倾角最大相差 `0.270°`，七姿躯干零跨档。臂段在固定水平轴与随躯干重正交轴下可相差约 `9–18°`，固定朝向口径有 `2/28` 段跨档。P6B 中性右上臂的最近轴领先量为冻结 `9.49°`、固定朝向 `18.81°`。非冻结轴系只提供优化和诊断证据。
- **生效配置。** P5F 四开关、P5D 快路径、P7B 影子模式与路线 A/B 默认值和当期 SPEC 一致。P9S 建议明确路线 A/B 与产品 A/B 的命名空间，并区分 `q+t` 姿态哈希和完整 NPZ 哈希。当前[模块规范](SPEC.md)已补录两项。`q+t` 只绑定姿态及平移的原生 float32 数组字节。

## 复跑与证据索引

在上述审计目录中按 `run.md` 配置 Azimuth CPU 环境，将探针复制到新归档后执行 `contact/bind_samples.py`、`contact/probe_contact_support.py`、`proxy/probe_e2.py` 与 `direction/run_e4_cpu.ps1`，再运行 `verify_audit.py`。关键收据与逐姿态 CSV 均在原归档内。

- **E1 接触、E3 静力** `contact/E1-E3-receipt.json`、`contact/E1-contact.csv`、`contact/E3-support.csv`。
- **E2 几何代理** `proxy/E2-summary.json`、`proxy/E2-exact-evidence.json`、`proxy/E2-proxy-per-pose.csv`。
- **E4 方向与配置** `direction/E4_direction_receipt.json`、`direction/E4_direction.csv`、`direction/configuration_source_receipt.json`。

原生姿态、平移、形体系数及 NPZ 的契约见 [`body.py:67–108`](body.py#L67)。姿态摘要实现见 [`p4_stage2_pilot.py:112`](p4_stage2_pilot.py#L112)。模型、形体系数和运行上下文由资产锁和完整文件哈希补齐。

## 后续报告约束

P9A/P9B 每轮并报 GPU 优化代理读数、CPU 冻结原网格证书和独立意图裁决。任何优化贴合窗口只用于其登记的搜索阶段。冻结放行沿用独立验收口径。
