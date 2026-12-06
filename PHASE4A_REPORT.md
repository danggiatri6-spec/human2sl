# human2sl Phase 4A：Second Life Bento Skeleton 完整实现报告

> 日期：2026-12-06  
> 分支：`feat/project-bootstrap`  
> 基准提交：`0ac5eff`  
> 范围：SL Bento Skeleton 官方解析、完整骨骼数据结构、MakeHuman→SL 映射表与 3D 视口骨骼渲染（未开始 Weight、Morph、Collada）

---

## 一、官方骨骼规范与来源

- **SL 官方骨骼定义**：`assets/reference/sl_avatar/avatar_skeleton.xml`（来源：Linden Lab `secondlife/viewer` `main` 分支 `indra/newview/character/avatar_skeleton.xml`，**LGPL-2.1**，版本 `2.0`，`43,221` 字节，SHA256: `ADF352F0F4A65F19CBFD4665FC71C0450BC0A23A489AC6EB52987E343F221E19`）。
- **实测解析数量**：**`133` 根官方骨骼**（含 Base 躯干/四肢、30 根 Bento 手指骨骼、面部/眼/耳/唇/舌骨骼，以及 Wing/Tail/HindLimb 扩展骨骼）+ **`26` 个 Collision Volumes**。
- **MakeHuman 源骨骼**：`C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data\rigs\default.mhskel`（CC0，**`163` 根骨骼**，由 `base.obj` 关节顶点索引精确计算三维绑定位姿）。

---

## 二、核心实现与坐标变换

1. **[skeleton_engine.py](src/human2sl/core/skeleton_engine.py)**：
   - 实现 `BentoBone`（含 `parent`、`children`、`bind_position`、`bind_rotation`、`local_transform`、`global_transform`、`joint_limits`、`source`、`confidence`、`mapped_source_bone`、`mapping_status`）与 `BentoSkeleton`（支持前序遍历、循环检测、根骨骼校验、全局矩阵递归计算、JSON 导入/导出与 `convert_skeleton_coordinate_system`）。
   - 坐标与单位转换（MakeHuman Y-up 分米 → SL Z-up 米）往返最大误差实测 **`0.00000144 m`**（`< 2e-6`）。
2. **[skeleton_mapping.py](src/human2sl/core/skeleton_mapping.py)**：
   - 建立 MakeHuman `default.mhskel` → SL `avatar_skeleton.xml` 映射表，严格区分 4 类映射方式：
     - `direct_name`：**`46` 根**（含 `mPelvis`、`mHead`、`mCollar/Shoulder/Elbow/Wrist`、`mHip/Knee/Ankle` 及 30 根 Bento 手指骨骼）
     - `anatomical_position`：**`15` 根**（脊柱、脚趾、下颌、舌骨等）
     - `multi_source`：**`4` 根**（`mFootLeft/Right`、`mFaceLipUpper/LowerCenter`）
     - `unmappable`：**`68` 根**（`mTail1..6`、`mWing1..4`、`mHindLimb1..4` 及 MakeHuman 无对应微表情骨骼——明确标记 `unmappable` 与 `needs_manual_calibration=True`，绝不伪装成功）。
   - **映射实测统计**：总骨骼 `133` 根，成功映射 **`65` 根**，未映射 **`68` 根**，平均置信度 **`0.895`**；因 MakeHuman 为 A-Pose 而 SL 为 T-Pose，全骨骼平均位置偏差 `353.41 mm`（最大 `620.32 mm` 位于手腕/手指末端，后续 Phase 4B 权重绑定前需结合 A-Pose→T-Pose 骨骼旋转对齐）。
3. **3D 视口骨骼显示（[gl_viewport.py](src/human2sl/preview/gl_viewport.py)、[main_window.py](src/human2sl/app/main_window.py)）**：
   - 在 Qt + OpenGL 3D 视口中新增 `set_skeleton()` 与 `_draw_skeleton()` 实时 3D 骨骼连线与关节点绘制（及工具栏 `Skeleton` 开关）。

---

## 三、测试、可视化与分项验收

- **自动化测试（[test_phase4a_bento_skeleton.py](tests/test_phase4a_bento_skeleton.py)）**：保留全部 52 项既有测试 + 新增 3 项 Phase 4A 专项测试（133 骨数量/层级/矩阵校验、循环拦截、真实 MakeHuman 163→133 映射与 JSON 回环），完整 `pytest` **55 项全部通过**。
- **可视化与数据产物（会话目录 `phase4a_outputs/`）**：
  - `sl_bento_mapped_skeleton.json`、`01_sl_bento_front.png`、`02_sl_bento_side.png`、`03_mh_vs_sl_skeleton_mapping.png`。
- **分项验收区分**：
  - **代码测试通过**：是（55/55 通过）。
  - **Second Life Viewer 实际验证**：未执行（Collada 导出与权重将在后续 Phase 4B/4C 实现后统一在 SL Viewer 验证）。
