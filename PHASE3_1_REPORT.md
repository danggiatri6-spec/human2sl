# human2sl Phase 3.1：Second Life 官方 Avatar UV 资产与映射基准报告

> 日期：2026-12-06  
> 分支：`feat/project-bootstrap`  
> 范围：官方 SL `.llm` 参考资产采集、MakeHuman ↔ SL 网格对应关系研究与 `UVMappingEngine` 实测验证

---

## 一、官方 SL 资产获取与完整性

已从 Linden Lab 官方开源仓库 `https://github.com/secondlife/viewer`（`main` 分支，`indra/newview/character/`，LGPL-2.1）获取原始 Classic Avatar 资产并保存于 `assets/reference/sl_avatar/`（保持只读不变），详见 [docs/SL_UV_REFERENCE.md](docs/SL_UV_REFERENCE.md)：
- `head/avatar_head.llm`（`1,132` 顶点，`1,844` 面，4 个退化 UV 面）
- `upper/avatar_upper_body.llm`（`2,211` 顶点，`3,688` 面，2 个退化 UV 面）
- `lower/avatar_lower_body.llm`（`977` 顶点，`1,654` 面，0 个退化 UV 面）
- `avatar_lad.xml`（Avatar 定义 XML）

---

## 二、MakeHuman 与 SL 网格对应关系研究

1. **坐标系与姿态差异**：
   - MakeHuman `base.obj`：**Y-up、+Z 朝前、X 左右对称、A-Pose**（手臂下垂约 45°），单网格 `13,380` 顶点 / `26,756` 面。
   - SL Classic `.llm`：**Z-up、+X 朝前、Y 左右对称、T-Pose**（手臂水平展开），Head/Upper/Lower 独立三网格共 `4,320` 顶点 / `7,186` 面。
2. **表面投影实测误差（法线点积 `> 0.2` 过滤背面误匹配）**：
   - **Head**：`1,844/1,844` 面成功投影，平均误差 `0.0236 m`（P95=`0.0850 m`，最大 `0.1335 m`）。误差主要集中在耳廓与眼窝/唇线细节处。
   - **Upper Body**：`3,682/3,688` 面投影，平均误差 **`0.2425 m`**（最大 `0.4957 m`）。**原因明确**：MakeHuman 为 A-Pose 而 SL Upper 为 T-Pose，手臂与手掌在刚性对齐下无法重合，必须先做骨骼姿态对齐（A-Pose → T-Pose）或分段地标对齐。
   - **Lower Body**：`1,654/1,654` 面投影，平均误差 `0.1116 m`（最大 `0.2813 m`），主要来自双腿站姿开合角差异。

---

## 三、现有 `UVMappingEngine` 能力验证与边界区分

1. **现有能力**：
   - 修复 `build_region_mapping(..., skip_degenerate=True)` 后，`UVMappingEngine` 与 `remap_texture` 已成功处理真实 `avatar_head.llm`（映射 `1,840/1,844` 有效面，跳过 4 个官方退化 UV 面，目标 UV 覆盖率 `80.2%`，重叠率 `0.9%`）。
2. **缺失能力（明确区分）**：
   - `UVMappingEngine` 目前只负责**执行已知 `(source_face, target_face)` 对应关系下的插值与校验**，尚不具备**自动跨拓扑表面对应生成器**（含 A-Pose→T-Pose 姿态对齐、面部地标 TPS 形变与重心反求）。
   - 此外，`SL -> MH` 质心最近邻会遗漏高密度源网格上的大量面片（`unmapped=7468`），后续必须采用**目标像素→SL 三角面→三维点投影→MakeHuman 源三角面重心采样**的逆向映射管线。

---

## 四、可视化验收产物（会话目录 `phase3_1_visuals/`）

- `01_sl_head_uv.png`、`02_sl_upper_uv.png`、`03_sl_lower_uv.png`（真实 SL 官方 UV 布局）
- `04_mh_vs_sl_mesh_comparison.png`（MakeHuman 与 SL 网格正交叠图对比）
- `05_landmark_correspondence.png`（头顶/下巴/左右耳地标对比）
- `06_surface_projection_error_map.png`（Head/Upper/Lower 表面投影误差热力图）
- `07_sl_head_uv_coverage_map.png`（真实 SL Head UV 映射覆盖率与空洞图，使用合成棋盘格纹理）

---

## 五、验收标准逐条回答

1. **是否已经取得可信的 SL 目标 UV 数据？** **是**（Linden Lab 官方 `secondlife/viewer` `.llm` 原始文件，已校验 SHA256）。
2. **是否取得了对应的真实目标网格？** **是**（Head `1,844` 面、Upper `3,688` 面、Lower `1,654` 面）。
3. **MakeHuman 与 SL 网格是否存在拓扑差异？** **是**（顶点数、面数、坐标系、姿态均不同，不能用顶点索引直接映射）。
4. **现有引擎能否处理真实源目标映射？** **部分能**：`UVMappingEngine` 与 `TextureRemap` 可处理真实 SL 目标 UV 数据；但**自动跨拓扑表面对应生成器**尚未实现。
5. **哪些区域能够稳定转换？** **Head 颅骨与面部主体**在刚性对齐后误差最小（平均 `2.36 cm`），配合面部地标（眼角、鼻尖、嘴角、耳廓）可实现稳定映射；**Upper 躯干中心**相对稳定。
6. **哪些区域需要人工地标或映射修正？** **Upper 手臂与手部**（A-Pose vs T-Pose 差异，必须姿态对齐）、**Lower 双腿内侧**（站姿差异）以及 **面部五官细节（眼/鼻/唇/耳）**（需地标约束防止跨特征投影）。
7. **是否具备开始真实皮肤端到端测试的条件？** **暂不完全具备**：仍缺少两个前置条件——（a）真实 MakeHuman 皮肤漫反射 PNG 测试资产；（b）基于地标与姿态对齐的逆向表面对应生成器。
