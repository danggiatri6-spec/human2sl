# human2sl Phase 3.3A.2：Head 真实纹理映射归因、修复与完整验收报告

> 日期：2026-12-06  
> 分支：`feat/project-bootstrap`  
> 基线提交：`ed4f9ca`  
> 范围：仅 Head 区域逐面/逐像素追踪、覆盖率归因、对应修复与验收（未扩展至 Upper/Lower/Skeleton/Weight/Collada）

---

## 一、核心根因发现与修复

在 Phase 3.3A.1 中，`335` 个无效面全部集中在后脑/头皮 UV 岛（Island 4/5：`276/316` 无效）及正面局部。通过逐面法线与三角面缠绕检查发现：
- **根本原因**：MakeHuman `base.obj` 的三角面顶点缠绕顺序（face winding）与 SL `avatar_head.llm` 相反，`np.cross(v1-v0, v2-v0)` 计算出的面法线指向网格**内部**（与 SL 外法线点积 `-0.996`），导致 `SurfaceCorrespondenceEngine` 的法线过滤器（`<= 65°`）把距离仅 `5.8 mm` 的正确头皮对应面拒绝，迫使其去匹配 90 mm 以外的错误面。
- **修复方案**（[surface_correspondence.py](src/human2sl/core/surface_correspondence.py)）：在 `_face_centroids_and_normals()` 中对 3D 闭合/半闭合壳体（`face_count >= 16`）增加全局外法线一致性校验（`orient_outward=True`），在不放宽 `40 mm / 65° / 40 mm` 任何阈值的前提下恢复真实外法线。

---

## 二、逐面追踪与对应质量对比（修复前后）

| 指标 | Phase 3.3A.1（修复前） | Phase 3.3A.2（修复后） | 变化 |
| :--- | :---: | :---: | :---: |
| 有效几何对应面（面数占比） | `1,509 / 1,844` (`81.83%`) | **`1,834 / 1,844` (`99.46%`)** | **`+325` 面 (`+17.63%`)** |
| 无效面（`B_surface_correspondence_failed`） | `335` (`18.17%`) | **`10` (`0.54%`)** | **`-325` 面** |
| 平均投影误差 | `11.13 mm` | **`5.03 mm`** | **`-6.10 mm`** |
| P95 投影误差 | `32.52 mm` | **`13.66 mm`**（已 `< 15 mm`） | **`-18.86 mm`** |
| 最大有效误差 | `39.51 mm` | `35.48 mm` | `-4.03 mm` |
| 平均法线夹角 | `43.7°` | **`30.3°`** | `-13.4°` |
| 往返平均误差 | `3.19 mm` | `3.21 mm` | 持平 |

- 剩余 `10` 个无效面（Island 0 占 5 个、Island 1 占 5 个）仍严格保留 `invalid` 标记，未强行标为成功。

---

## 三、逐像素来源追踪与 1024 / 2048 覆盖率归因

通过 [texture_remap.py](src/human2sl/core/texture_remap.py) 的 `enable_trace=True` 开关实现零生产开销的逐像素来源追踪：

| 像素来源类别 (`PixelSourceCategory`) | 1024 × 1024 像素数（占比） | 2048 × 2048 像素数（占比） | 说明 |
| :--- | :---: | :---: | :--- |
| `native_uv_blank` | `185,574` (`17.70%`) | `750,086` (`17.88%`) | 官方 SL UV 原生留白（保持 `Alpha=0` 透明） |
| `sampled_successfully` | `706,442` (`67.37%`) | `2,821,838` (`67.28%`) | 有效采样 MakeHuman 真实皮肤像素 |
| `protected_region` | `156,560` (`14.93%`) | `622,380` (`14.84%`) | 眼/鼻/嘴保护区有效采样像素（Padding 0 改动） |
| **有效纹理总覆盖（采样+保护区）** | **`863,002` (`82.30%`)** | **`3,444,218` (`82.12%`)** | 与理论 UV 覆盖率（`81.59%` / `81.37%`）一致 |
| `correspondence_invalid` | `0` (`0.00%`) | `0` (`0.00%`) | 10 个无效面位于折叠/重叠边缘，未产生可见像素空洞 |
| `source_texture_out_of_bounds` | `0` (`0.00%`) | `0` (`0.00%`) | 源 UV 全部在 `[0, 1]` 合法区间内 |
| `rasterization_gap` / `padding_pixel` | `0` / `0` | `0` / `0` | 理论 UV 岛内像素已完整采样 |

### 覆盖率差异 11 项归因结论
1. `1509/1844` 与 `54.33%` 差异的主因是此前 316 个后脑/头皮大面积 UV 岛面片因法线反转被拒绝（而非光栅化或 V 轴错误）；修复外法线后，有效采样像素覆盖率从 `54.33%` 跃升至 **`82.30%`**（与 `81.59%` 理论覆盖率对齐，差异 `+0.71%` 来自光栅化边缘像素包容规则）。
2. V 轴方向（`y = (1 - v) * (H - 1)`）、重心坐标、双线性边界夹紧、2×2 超采样与 1024/2048 分辨率边缘差异（`0.18%`）均已通过独立单元测试验证。

---

## 四、输入/输出资产与人工图像检查

- **输入资产**：
  - `C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data\3dobjs\base.obj`（SHA256: `BEA00279464133E86B634220CD2774EBF3B470DE280D11222A6B2269E4A8D950`）
  - `C:\Users\Administrator\3d-gen\public\assets\textures\skin_young_african_female.jpg`（SHA256: `0C3061578631720404A47C1BC1B6DF404EDE92A1CBD65E759A51972379E84389`）
  - `assets/reference/sl_avatar/head/avatar_head.llm`（SHA256: `2CEE010A3B15CFF6E6489D34BED7FE6127167CE82FE98DADCE49F6936231939E`）
- **输出图像（会话目录 `phase3_3a2_outputs/`）**：
  - `01_sl_head_skin_1024_final.png`、`02_sl_head_skin_2048_final.png`、`03_uv_islands_coverage.png`、`04_mapping_success_fail_1024.png`、`05_invalid_faces_map.png`、`06_pixel_trace_breakdown_1024.png`、`07_before_after_1024_comparison.png`。
- **人工目视检查结论**：
  - 已直接查看 `01_sl_head_skin_1024_final.png` 与 `07_before_after_1024_comparison.png`：20 个 UV 岛全部对齐填充，眼/鼻/嘴/耳/发际线位置正确，原生留白完全透明；**但仍可观察到额头、脸颊与头皮存在一定程度的低模三角面块状感（faceting）**，原因是当前每个 SL 大三角面仅绑定单一 MakeHuman 源三角面做线性映射，尚未实现子像素级多源面片连续采样。

---

## 五、分项验收结论（严格区分）

- **代码测试通过**：**是** — 保留全部 45 项既有测试 + 新增 Phase 3.3A.2 追踪与回归测试，完整 `pytest` 全部通过。
- **真实纹理生成通过**：**是** — 真实 MakeHuman 皮肤已成功输出 1024×1024 与 2048×2048 SL Head PNG（82.30% / 82.12% 有效覆盖，0 保护区修改）。
- **视觉质量通过**：**部分通过（可用但有改进空间）** — 器官定位与 UV 岛完整度大幅提升，但低模三角面块状感需后续引入逐像素三维反投影平滑采样进一步消除。
- **Second Life Viewer 实际导入验证**：**未执行** — 本阶段未包含 SL 客户端/上传器实测，列为后续端到端整体验收项。
