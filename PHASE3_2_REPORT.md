# human2sl Phase 3.2：姿态标准化与高精度表面对应引擎报告

> 日期：2026-12-06  
> 分支：`feat/project-bootstrap`  
> 范围：坐标系标准化、人体地标系统、A-Pose→T-Pose 姿态标准化、分区域表面对应引擎（不开发骨骼权重/Collada 导出/真实皮肤接入）

---

## 一、新增核心模块

1. **[coordinate_engine.py](src/human2sl/core/coordinate_engine.py)**
   - 实现 `CoordinateSystem`（`MAKEHUMAN_Y_UP` / `SL_Z_UP`）、`Transform3D`、`convert_coordinate_system()`、`normalize_avatar_orientation()` 与 `validate_coordinate_transform()`。
   - 保持原始模型不可变，真实 MakeHuman 模型往返可逆误差实测 `0.00000191`（`< 2e-6`）。
2. **[landmarks.py](src/human2sl/core/landmarks.py)**
   - 定义 `HEAD_LANDMARKS`（15 项）、`UPPER_LANDMARKS`（11 项）、`LOWER_LANDMARKS`（9 项）标准地标目录及 `LandmarkPoint` / `LandmarkSet`（含来源、置信度、坐标系）。
   - 对无法仅靠几何极值可靠识别的局部五官/关节（如眼中心、嘴角、肘部、膝盖），明确记入 `unreliable_landmarks` 而非虚构，并支持 `merge_manual_landmarks()` 接入人工标注。
3. **[pose_normalization.py](src/human2sl/core/pose_normalization.py)**
   - 非破坏性姿态标准化（原始 MakeHuman 模型完全保留）：
     - **Head**：基于几何地标的 3D 正则化 Thin-Plate Spline (TPS) 形变，地标平均误差从 `0.2110 m` 降至 `0.0041 m`（`4.1 mm`）。
     - **Upper**：自动检测 MakeHuman A-Pose 与 SL T-Pose 手臂夹角（实测左/右臂旋转 `+39.67° / -39.67°`）并做肩部平滑抬臂后执行 TPS，地标平均误差从 `0.5930 m` 降至 `0.0384 m`。
     - **Lower**：地标误差从 `0.2267 m` 降至 `0.0058 m`。
4. **[surface_correspondence.py](src/human2sl/core/surface_correspondence.py)**
   - 实现逐三角面最近点投影（`_closest_point_on_triangle` + 精确重心坐标）、法线夹角约束（`<= 65°` 防正反面错配）、正反向往返一致性检查（`roundtrip_distance`）与高误差区域显式无效标记（绝不强行填充）。

---

## 二、Head / Upper / Lower 实测对应质量（真实 MakeHuman 女性模型 → 官方 SL `.llm`）

| 区域 | 目标面数 | 有效映射面（覆盖率） | 无效标记面（比例） | 平均误差 | P95 误差 | 最大有效误差 | 平均法线夹角 | 往返平均误差 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Head** | `1,844` | `1,514` (`82.1%`) | `330` (`17.9%`) | `12.70 mm` | `35.20 mm` | `39.98 mm` | `43.7°` | `3.92 mm` |
| **Upper** | `3,688` | `2,970` (`80.5%`) | `718` (`19.5%`) | `35.72 mm` | `71.56 mm` | `79.64 mm` | `43.5°` | `19.84 mm` |
| **Lower** | `1,654` | `1,012` (`61.2%`) | `642` (`38.8%`) | `49.99 mm` | `77.81 mm` | `79.78 mm` | `42.5°` | `22.29 mm` |

### 如实对照 Head 第一轮工程目标（`mean <= 5 mm`、`p95 <= 15 mm`）
- **当前尚未达到 `5 mm / 15 mm` 目标**（当前实测 `mean = 12.70 mm`、`p95 = 35.20 mm`）。
- **原因分析**：当前仅使用了 7 个纯几何外轮廓地标（头顶、额头、鼻尖、下巴、左右耳、颈中心），尚无**眼角、鼻翼、嘴角**等五官内部精确地标约束，因此脸颊/眼窝/耳廓内部存在局部几何曲率差异；此外 SL `avatar_head.llm` 内部口腔/睫毛面片法线翻转，已被正确拦截并标记为 `invalid`（`330` 面）。
- **对比 Phase 3.1 的真实提升**：Upper 平均误差从刚性对齐的 `242.5 mm` 降至 `35.72 mm`；Lower 从 `111.6 mm` 降至 `49.99 mm`；Head 从 `23.6 mm` 降至 `12.70 mm`。

---

## 三、自动化测试与可视化结果

1. **自动化测试（`tests/test_phase3_2_pose_and_correspondence.py`）**
   - 保留原有全部 33 项测试，新增 7 项 Phase 3.2 专项测试（坐标系可逆、地标提取与人工合并、三角面重心投影、法线正反面拦截、高误差拒绝、往返一致性拦截、真实 MakeHuman→SL 姿态标准化与 Head 对应验收），全部通过。
2. **可视化产物（会话目录 `phase3_2_visuals/`）**
   - `01_pose_normalized_comparison.png`、`02_face_landmarks_correspondence.png`、`03_head_correspondence_error.png`、`04_upper_correspondence_error.png`、`05_lower_correspondence_error.png`、`06_roundtrip_error_detection.png`、`07_invalid_mapping_regions.png`。

---

## 四、当前限制与下一阶段建议

1. **当前限制**：缺少五官（眼/鼻/嘴）与四肢关节（肘/膝）的精确顶点地标标注表；Upper 手掌与 Lower 足部在复杂局部几何处仍有较大投影误差。
2. **下一阶段建议**：
   - 在进入真实皮肤 PNG 端到端转换前，先补充一组经校验的 MakeHuman ↔ SL Head 面部关键地标索引表（眼角、鼻翼、嘴角、耳廓），将 Head 平均误差压入 `<= 5 mm`、P95 压入 `<= 15 mm`；随后基于 `SurfaceCorrespondence` 的逆向重心采样打通 MakeHuman 真实皮肤 PNG 到 SL Head/Upper/Lower 1024/2048 贴图端到端输出。
