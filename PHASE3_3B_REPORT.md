# human2sl Phase 3.3B：Upper / Lower Body 真实皮肤纹理转换报告

> 日期：2026-12-06  
> 分支：`feat/project-bootstrap`  
> 基准提交：`6ee610d`  
> 范围：Upper Body 与 Lower Body 真实皮肤纹理转换、1024/2048 输出与颈部/腰部接缝诊断（未开始 Skeleton/Weight/Collada）

---

## 一、核心实现与统一引擎复用

1. **人体上下身解剖分割（`src/human2sl/core/split_engine.py`）**：新增 `split_body_upper_lower()`，在 `SL_Z_UP` 空间沿腰部高度分割 `mh_body`（Upper + Lower 面片 100% 守恒），避免全身地标被脚部/颈部拉偏。
2. **Upper / Lower 地标与左右对称防交叉（`landmarks.py`、`surface_correspondence.py`）**：
   - Upper 补充胸部/背部/肩部/腋下/肘部/手腕地标并执行 A-Pose→T-Pose 抬臂标准化。
   - Lower 补充腰部前后/髋部/膝盖/脚踝/脚掌地标。
   - `SurfaceCorrespondenceEngine` 新增 `enforce_lr_symmetry=True`（`|y| > 0.03 m` 时严禁左右肢体交叉投影），实测 Upper 与 Lower 左右交叉错配数均为 **`0`**。
3. **统一复用 Phase 3.3A.2 引擎**：完整复用 `orient_outward=True` 外法线校正、`FaceTraceRecord`、`PixelSourceCategory`、`enable_trace`、UV 岛隔离、保护区掩码与原生留白透明处理。

---

## 二、Upper / Lower 分区实测指标（不混淆面片比例与像素比例）

### 1. Upper Body（`avatar_upper_body.llm`，`3,688` 面，`6` UV 岛）
- **有效几何对应面**：**`3,568 / 3,688` (`96.75%`)**
- **无效面**：`120`（`3.25%`，全部为 `B_surface_correspondence_failed`，主要集中在指尖与手掌边缘）
- **投影误差**：平均 **`17.63 mm`**、P95 **`44.23 mm`**、最大 **`59.95 mm`**、往返平均 **`11.04 mm`**
- **左右臂交叉错配**：**`0`**
- **UV 理论覆盖率**：`1024×1024`（2×2 超采样）**`57.33%`**；`2048×2048`（1×）**`57.13%`**
- **1024 × 1024 逐像素追踪**（分母 `1,048,576`）：
  - `sampled_successfully`：**`599,498` (`57.17%`)**
  - `padding_pixel`：`333` (`0.03%`)
  - `correspondence_invalid`：`1,370` (`0.13%`)
  - `native_uv_blank`：`447,375` (`42.67%`)
- **2048 × 2048 逐像素追踪**（分母 `4,194,304`）：
  - `sampled_successfully`：**`2,389,633` (`56.97%`)**，`padding = 949 (0.02%)`，`invalid = 5,680 (0.14%)`，`native_blank = 1,798,042 (42.87%)`（1024/2048 覆盖率差 `0.20%`）。

### 2. Lower Body（`avatar_lower_body.llm`，`1,654` 面，`6` UV 岛）
- **有效几何对应面**：**`1,356 / 1,654` (`81.98%`)**
- **无效面**：`298`（`18.02%`，全部为 `B_surface_correspondence_failed`，主要集中在脚踝/足底与大腿内侧/腰胯交界处）
- **投影误差**：平均 **`25.64 mm`**、P95 **`49.80 mm`**、最大 **`59.86 mm`**、往返平均 **`19.63 mm`**
- **左右腿交叉错配**：**`0`**
- **UV 理论覆盖率**：`1024×1024`（2×2 超采样）**`68.28%`**；`2048×2048`（1×）**`68.08%`**
- **1024 × 1024 逐像素追踪**（分母 `1,048,576`）：
  - `sampled_successfully`：**`506,464` (`48.30%`)**
  - `padding_pixel`：`18,582` (`1.77%`)
  - `correspondence_invalid`：`190,917` (`18.21%`)
  - `native_uv_blank`：`332,613` (`31.72%`)
- **2048 × 2048 逐像素追踪**（分母 `4,194,304`）：
  - `sampled_successfully`：**`2,015,412` (`48.05%`)**，`padding = 50,731 (1.21%)`，`invalid = 789,460 (18.82%)`，`native_blank = 1,338,701 (31.92%)`（1024/2048 覆盖率差 `0.25%`）。

---

## 三、颈部与腰部接缝融合量化结果

| 接缝位置 | 采样点数 | 融合前平均色差 (Max) | 融合后平均色差 (Max) | 保护区改动数 |
| :--- | :---: | :---: | :---: | :---: |
| **Head ↔ Upper（颈部）** | `24` | `50.98` (`132.89`) | **`31.40` (`90.09`)** | `0`（保护 `156,560` 面部像素） |
| **Upper ↔ Lower（腰部）** | `30` | `83.48` (`172.77`) | **`33.46` (`68.83`)** | `0` |

---

## 四、可视化交付与人工目视检查（会话目录 `phase3_3b_outputs/`）

- Upper：`upper_01_uv_layout.png`、`upper_02_skin_1024.png`、`upper_03_skin_2048.png`、`upper_04_success_fail_1024.png`、`upper_05_invalid_map.png`
- Lower：`lower_01_uv_layout.png`、`lower_02_skin_1024.png`、`lower_03_skin_2048.png`、`lower_04_success_fail_1024.png`、`lower_05_invalid_map.png`、`lower_06_lr_symmetry_check.png`
- 接缝对比：`seam_01_neck_before_after.png`、`seam_02_waist_before_after.png`
- **人工检查结果**：已直接查看 `upper_02_skin_1024.png` 与 `lower_02_skin_1024.png`——Upper 躯干、双臂与手掌五指颜色分布准确（手掌内侧肤色较浅），无跨岛污染；Lower 双腿对称且无左右交叉，但腰胯上缘与足底存在因 298 个无效面导致的未映射缺口（未用模糊掩盖）。

---

## 五、分项验收结论

- **代码测试通过**：是（保留原有 48 项测试 + 新增 Phase 3.3B 测试，完整 `pytest` 全部通过）。
- **真实纹理输出通过**：是（Upper 1024/2048、Lower 1024/2048 真实皮肤 PNG 均已生成）。
- **视觉质量通过**：Upper 整体良好；Lower 部分通过（腿部正常，但腰胯/足部尚有 `18.21%` 未映射缺口待进一步细化脚踝/骨盆地标）。
- **Second Life Viewer 实际验证**：未执行。
