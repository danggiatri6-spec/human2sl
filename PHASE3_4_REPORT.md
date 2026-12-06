# human2sl Phase 3.4：全身皮肤纹理整合完整交付报告

> 日期：2026-12-06  
> 分支：`feat/project-bootstrap`  
> 基准提交：`706860f`  
> 范围：Head / Upper / Lower 统一 `AvatarSkinSet` 资产管理、全身肤色校准、双接缝融合与 6 张 1024/2048 PNG 输出（未进入 Skeleton/Weight/Morph/Collada）

---

## 一、统一资产管理与输入输出 SHA256

在 [skin_pipeline.py](src/human2sl/core/skin_pipeline.py) 中实现 `AvatarSkinRegionAsset`、`AvatarSkinSet`（支持 `save_project()` / `load_project()` 保存与重载 6 张 PNG、原始备份及 `skin_set_manifest.json`）与 `run_full_avatar_skin_pipeline()`。

- **输入资产**：
  - `C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data\3dobjs\base.obj`（`BEA00279464133E86B634220CD2774EBF3B470DE280D11222A6B2269E4A8D950`）
  - `C:\Users\Administrator\3d-gen\public\assets\textures\skin_young_african_female.jpg`（`0C3061578631720404A47C1BC1B6DF404EDE92A1CBD65E759A51972379E84389`）
  - `assets/reference/sl_avatar/{head,upper,lower}/*.llm`
- **输出 6 张真实 PNG（会话目录 `phase3_4_outputs/`）**：
  - `head_1024.png` (`1024×1024` RGBA, SHA256: `67F14DE9B94515386F045EAFF8575F9A2B14338D18E363B9AE88CD6F7FA0CFA2`)
  - `head_2048.png` (`2048×2048` RGBA, SHA256: `DA4EA17681838DA63806E0CDF4A76CD312DA7854A71C6E50DF8376524D2DFD6E`)
  - `upper_1024.png` (`1024×1024` RGBA, SHA256: `523707B0C3B75444F652B9B9B5656D7A9CBAF4C26E326FF691A90506E0E8CD75`)
  - `upper_2048.png` (`2048×2048` RGBA, SHA256: `3D3608C5D22E130D43891835061E044AE9EE7B21D5A034A407D7EED8CCD64BAB`)
  - `lower_1024.png` (`1024×1024` RGBA, SHA256: `EEF9536CF4027FE5134D20C74193318D731A62B730BB6434F83F9B5F207ADE93`)
  - `lower_2048.png` (`2048×2048` RGBA, SHA256: `042505F9EB2109FCA56A2E747CD7424AED47D7D17AF641428A9967A33AB90906`)

---

## 二、全身肤色校准与接缝量化指标

1. **全身肤色统一（以 Head 非保护区不透明皮肤为锚点 `RGB = (82.84, 48.33, 34.71)`）**：
   - **Upper**：平均 RGB 从 `(107.81, 63.41, 45.12)` 校准至 **`(91.00, 53.07, 37.84)`**，亮度差从 `17.50` 降至 **`5.58`**。
   - **Lower**：平均 RGB 从 `(106.62, 64.67, 47.27)` 校准至 **`(90.61, 53.73, 39.15)`**，亮度差从 `18.13` 降至 **`5.99`**。
   - **保护区与透明留白**：眼/鼻/嘴保护区（`156,560` 像素 @1024）与原生 `Alpha=0` 留白区改动均为 `0`。
2. **颈部与腰部接缝**：
   - **Head ↔ Upper（颈部，24 点）**：平均色差 `59.10` (Max `132.89`) → **`34.35`** (Max `76.75`)。
   - **Upper ↔ Lower（腰部，30 点）**：平均色差 `83.99` (Max `123.01`) → **`33.63`** (Max `50.00`)。
3. **无效面保留**：Head `10` 面、Upper `120` 面、Lower `100` 面均保持 `invalid` 标记，未伪造填充。

---

## 三、测试、目视检查与分项验收（严格区分）

- **代码测试通过**：**是** — 保留全部 50 项既有测试 + 新增 Phase 3.4 校准/保存重载/6 PNG 全链路回归测试（`tests/test_phase3_4_full_skin_pipeline.py`），完整 `pytest` **52 项全部通过**。
- **真实纹理整合通过**：**是** — 6 张 1024/2048 PNG、原始备份及 `skin_set_manifest.json` 均已生成并验证可重载。
- **视觉质量通过**：**部分通过** — 已直接查看 2D 三区域并列检查图 `preview_2d_three_regions_1024.png`（明确标注为二维 UV 检查图，不冒充全身 3D 预览）：Head/Upper/Lower 肤色已统一、原生留白透明；但大三角面处的低模块状感与 Lower 剩余 `100` 个无效面留白仍存在。
- **Second Life Viewer 实际验证**：**未执行**。
