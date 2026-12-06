# human2sl Phase 3.3A.1：Head UV 覆盖率与真实纹理映射专项修复报告

> 日期：2026-12-06  
> 分支：`feat/project-bootstrap`  
> 范围：仅针对 Head UV 覆盖率、官方理论栅格基准、无效面分类与防跨岛 Padding（未扩展至 Upper/Lower/Skeleton/Collada）

---

## 一、官方 `avatar_head.llm` UV 理论覆盖率基准（独立 Rasterizer 实测）

通过 [head_uv_diagnostics.py](src/human2sl/core/head_uv_diagnostics.py) 中的独立光栅化器直接对 `avatar_head.llm` 进行计算：
- **总面片 / 有效 UV 面 / 退化 UV 面**：`1,844` / `1,840` / `4`（`[690, 1522, 1528, 1539]`）
- **UV 岛数量**：**`20` 个**（按对称左右分布：`[508, 508, 167, 167, 158, 158, 48, 48, 18, 18, 11, 11, 6, 6, 2, 2, 2, 2, 2, 2]`）
- **2D UV 有效面积 / 重叠率**：`0.8169`（`81.69%`） / `0.38%`
- **理论栅格覆盖率**：
  - `1024 × 1024`（1× 采样）：**`81.29%`**（原生留白 `18.71%`）
  - `1024 × 1024`（2×2 超采样）：**`81.59%`**（超采样使边界覆盖提升 `+0.30%`）
  - `2048 × 2048`（1× 采样）：**`81.37%`**

---

## 二、无效面分类统计（`335 / 1,844` 无效面，绝不强行标为有效）

在 24 项面部+颅骨地标对齐下（地标误差 `0.2066 m → 0.0116 m`），`SurfaceCorrespondenceEngine`（`max_distance=40 mm`, `max_normal_angle=65°`, `max_roundtrip=40 mm`）统计结果如下：
- **有效映射面**：`1,509 / 1,844`（**`81.8%`**），平均误差 **`11.13 mm`**，P95 **`32.52 mm`**，最大有效误差 **`39.51 mm`**，往返平均误差 **`3.19 mm`**。
- **无效面分类（A–G）**：
  - `A_native_blank_or_untextured`：`0`（4 个退化 UV 面亦因几何距离超限或跳过未进入有效映射）
  - `B_surface_correspondence_failed`：**`335`（`100%` of invalid / `18.2%` of total）** — 全部位于与 MakeHuman 颅骨后脑/耳廓曲率差异超过 `40 mm` 的区域；面部正面眼/鼻/嘴区域无 `normal_mismatch` 错配。
  - `C_normal_filter_failed`：`0`
  - `D_roundtrip_failed`：`0`
  - `E/F/G`：`0`

> **精度目标诚实结论**：当前 `mean = 11.13 mm`、`p95 = 32.52 mm` **仍未达到** `<= 5 mm` / `<= 15 mm` 工程目标，原因为 MakeHuman 与 2003 版 `avatar_head.llm` 之间在后脑/耳背存在固有三维形态差异，纯几何地标 TPS 无法完全消除非对应拓扑曲率差。

---

## 三、覆盖率拆分指标（`1024 × 1024`，分母 = `1,048,576` 像素）

| 指标 | 占比 | 计算口径与说明 |
| :--- | :---: | :--- |
| `theoretical_uv_coverage` | **`81.59%`** | 官方 `avatar_head.llm` 2×2 超采样理论 UV 覆盖像素 / 总像素 |
| `valid_correspondence_coverage` | **`81.83%`** | `1,509 / 1,844` 有效对应目标三角面比例 |
| `sampled_texture_coverage` | **`54.33%`** | 实际从 MakeHuman 皮肤采样并写入目标画布的像素 / 总像素 |
| `padding_coverage` | **`1.32%`** | 同 UV 岛内边界延展填充像素 / 总像素（严禁跨岛、严禁污染保护区） |
| `genuine_unmapped_coverage` | **`25.93%`** | 位于理论 UV 岛内但因 335 个无效面而保持透明的真实未映射像素 / 总像素 |
| `protected_region_coverage` | **`14.93%`** | 眼/鼻/嘴保护区像素 / 总像素（Padding 与接缝处理改动数为 `0`） |

- **原生留白（`18.41%`）**：保持 `Alpha = 0` 完全透明，未计入转换失败。

---

## 四、可视化与自动化测试

- **可视化产物（会话目录 `phase3_3a1_outputs/`）**：
  1. `01_sl_head_theoretical_uv_1024.png` — 官方 Head UV 理论覆盖图
  2. `02_sl_uv_islands.png` — 20 个 UV 岛分区图
  3. `03_invalid_faces_classification.png` — 无效面分类图
  4. `05_facial_closeup_1024.png` — 面部局部纹理图
  5. `06_sl_head_skin_1024_final.png` — 1024 最终纹理（防跨岛 Padding + 原生留白透明）
  6. `07_sl_head_skin_2048_final.png` — 2048 最终纹理
- **自动化测试（`tests/test_phase3_3a1_head_uv_fix.py`）**：保留全部 42 项既有测试 + 新增 3 项（理论 UV 与 20 岛测试、防跨岛 Padding 与原生留白透明测试、无效面分类拒绝测试），全部 **45 项测试实际运行通过**。
