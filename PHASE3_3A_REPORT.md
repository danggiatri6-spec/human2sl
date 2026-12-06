# human2sl Phase 3.3A：真实 MakeHuman → Second Life Head 皮肤纹理转换验证报告

> 日期：2026-12-06  
> 分支：`feat/project-bootstrap`  
> 范围：仅 Head 区域真实皮肤纹理转换（未提前开发 Upper/Lower/Skeleton/Weight/Collada）

---

## 一、真实资产审计（来源、授权与 SHA256）

| 资产角色 | 文件路径 | 来源与许可证 | 规格 | SHA256 |
| :--- | :--- | :--- | :--- | :--- |
| MakeHuman Head Mesh | `C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data\3dobjs\base.obj`（`body` 组 + `african-female-young.target`） | MakeHuman 官方资产（**CC0**） | `4,258` 顶点 / `8,458` 面 | `BEA00279464133E86B634220CD2774EBF3B470DE280D11222A6B2269E4A8D950` |
| MakeHuman Skin Texture | `C:\Users\Administrator\3d-gen\public\assets\textures\skin_young_african_female.jpg` | 本地 MakeHuman 皮肤库（CC0 / MakeHuman 公开纹理） | `2048 × 2048` RGB JPEG，内部转 RGBA `sRGB` | `0C3061578631720404A47C1BC1B6DF404EDE92A1CBD65E759A51972379E84389` |
| SL 官方 Head Mesh & UV | `assets/reference/sl_avatar/head/avatar_head.llm` | Linden Lab `secondlife/viewer`（**LGPL-2.1**） | `1,132` 顶点 / `1,844` 面，UV `[0.002, 0.998]` | `2CEE010A3B15CFF6E6489D34BED7FE6127167CE82FE98DADCE49F6936231939E` |

---

## 二、Head 对应误差与地标统计（16 项面部几何地标）

- **新增地标**：从 Phase 3.2 的 7 个外轮廓地标扩展至 **16 个**（`crown`, `left_ear`, `right_ear`, `neck_center`, `chin`, `nose_tip`, `forehead`, `back_of_head`, `left_eye_center`, `right_eye_center`, `nose_bridge`, `left_nostril`, `right_nostril`, `mouth_center`, `left_mouth_corner`, `right_mouth_corner`），均记录在 `SL_Z_UP` 坐标系下。
- **地标对齐误差**：`0.2063 m` → **`0.0095 m` (`9.5 mm`)**。
- **Head 表面对应统计**（`max_distance=0.04m`, `max_normal_angle=65°`, `max_roundtrip=0.04m`）：
  - **有效映射面**：`1,526 / 1,844`（有效映射率 **`82.8%`**，较 Phase 3.2 提升 `+0.7%`）
  - **无效三角面**：`318 / 1,844`（比例 **`17.2%`**，主要为 SL 口腔内壁、睫毛与耳背折叠面，均明确标记为 `invalid` 未强行填充）
  - **平均误差**：**`11.19 mm`**（较 Phase 3.2 的 `12.70 mm` 降低 `1.51 mm`）
  - **P95 误差**：**`32.32 mm`**（较 Phase 3.2 的 `35.20 mm` 降低 `2.88 mm`）
  - **往返平均误差**：**`3.56 mm`**

> **对照工程目标诚实评估**：当前 `mean = 11.19 mm`、`p95 = 32.32 mm` **尚未达到** `mean <= 5 mm`、`p95 <= 15 mm` 的目标，主要由于 MakeHuman 与 2003 版 SL `avatar_head.llm` 在耳廓、眼眶深度与下颌轮廓上的固有拓扑差异，以及纯几何地标尚未达到顶点级精确对应。

---

## 三、真实皮肤纹理重映射与接缝处理结果

- **1024 × 1024 RGBA PNG（2×2 超采样抗锯齿 + 6 轮 Padding）**：
  - `mapped_pixel_count = 583,151`，`padded_pixel_count = 44,271`，`hole_pixel_count = 362,350`（含背景与 318 个无效面未映射区），UV 覆盖率 **`55.61%`**。
- **2048 × 2048 RGBA PNG（同套 `UVMappingData` + 8 轮 Padding）**：
  - `mapped_pixel_count = 2,323,142`，`padded_pixel_count = 124,982`，`hole_pixel_count = 1,511,466`，UV 覆盖率 **`55.39%`**。
- **接缝处理与保护区域**：
  - 颈部接缝采样 `42` 点：融合前平均色差 `35.02`（最大 `96.96`）→ 融合后平均色差 **`14.48`**（最大 `39.26`）。
  - 保护区域（`u=[0.30, 0.70], v=[0.35, 0.72]`，覆盖眼/鼻/嘴共 **`156,560` 像素**）：**改动像素数为 `0`**，原始备份 `head_backup` 完整保留。

---

## 四、可视化与输出文件清单（会话目录 `phase3_3a_outputs/`）

1. `01_mh_original_skin_2048.png` — 原始 MakeHuman 皮肤纹理（2048×2048）
2. `02_sl_head_uv_coverage.png` — SL Head UV 覆盖与空洞检测图
3. `03_sl_head_skin_1024.png` — 最终重映射 + 接缝处理后 SL Head 皮肤 PNG（1024×1024）
4. `04_sl_head_skin_2048.png` — 最终重映射 SL Head 皮肤 PNG（2048×2048）
5. `05_seam_before_after_1024.png` — 接缝处理前后对比图
6. `06_facial_closeup_eyes_nose_mouth_1024.png` — 眼睛/鼻子/嘴巴局部放大图
7. `07_invalid_mapping_faces.png` — 无效映射面片分布图

---

## 五、测试结果与验收状态分级

- **自动化测试**：保留全部 40 项既有测试 + 新增 2 项真实皮肤与拒错测试（`tests/test_phase3_3a_real_head_skin.py`），**42 项全部实际运行通过**（合成纹理测试与真实皮肤测试已严格分开）。
- **状态分级**：
  - **通过**：真实资产审计、真实皮肤 1024/2048 PNG 重映射、双线性采样与抗锯齿、UV Padding 与空洞检测、接缝色差下降、保护区 0 改动、42 项自动化测试。
  - **部分通过**：Head 表面对应精度（已优化至 `11.19 mm` / `32.32 mm`，但**未达** `<= 5 mm` / `<= 15 mm` 目标）。
  - **未通过 / 阻塞项**：因 Head 平均/P95 误差尚未进入 `5 mm / 15 mm` 区间，且 318 个无效面（含眼窝/唇内侧）导致 `362,350` 空洞像素，尚需在进入 Phase 3.3B（Upper/Lower）或生产发布前进一步补充人工精确五官顶点地标与局部修补策略。
