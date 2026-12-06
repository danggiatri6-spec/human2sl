# Second Life Classic Avatar UV Reference 数据集说明

> 建立日期：2026-12-06  
> 原始资产目录：`assets/reference/sl_avatar/`（原始二进制文件保持只读不变）

---

## 一、官方资产来源、版本、许可证与 SHA256

所有参考资产均直接下载自 Linden Lab 官方开源仓库 `https://github.com/secondlife/viewer`（`main` 分支，`indra/newview/character/` 目录），许可证为 **LGPL-2.1**（Linden Lab Second Life Viewer 开源协议）。

| 分类 | 文件路径 | 数据格式 | 字节数 | SHA256 |
| :--- | :--- | :--- | :---: | :--- |
| Head | `assets/reference/sl_avatar/head/avatar_head.llm` | `Linden Binary Mesh 1.0` | `1,665,493` | `2CEE010A3B15CFF6E6489D34BED7FE6127167CE82FE98DADCE49F6936231939E` |
| Upper | `assets/reference/sl_avatar/upper/avatar_upper_body.llm` | `Linden Binary Mesh 1.0` | `929,297` | `6A6E6598783E08CD68B34418FD8B9C9C24CAB7D8E2383524AC3445F6DF1E0DF4` |
| Lower | `assets/reference/sl_avatar/lower/avatar_lower_body.llm` | `Linden Binary Mesh 1.0` | `337,125` | `836A2C65C5B3516F7323A27ABFDE26F2E7E55162FE12CAEB72D8D83BF724DD72` |
| Spec | `assets/reference/sl_avatar/avatar_lad.xml` | XML（Avatar 定义） | `354,436` | `ACE7A7AEBAC5BEE593D2EC2F5A487404CF53859E54537D00E53173C8FA1EE2CD` |

---

## 二、几何与 UV 数据完整性检查（`load_llm` 实测）

1. **坐标系与姿态**：Second Life Classic Avatar 采用 **Z-up、+X 朝前、Y 左右对称、标准 T-Pose**（总高 `1.879 m`，臂展 `1.680 m`）。
2. **各部位网格与 UV 统计**：

| 部位 | 顶点数 (`V`) | 三角面数 (`F`) | 3D 包围盒 (`min` → `max`, 单位 m) | UV 范围 (`U`, `V`) | 零面积退化 UV 面 |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **Head** | `1,132` | `1,844` | `[-0.113, -0.098, 1.623]` → `[0.126, 0.098, 1.873]` | `U=[0.002, 0.998]`, `V=[0.002, 0.995]` | `4` (`[690, 1522, 1528, 1539]`) |
| **Upper** | `2,211` | `3,688` | `[-0.123, -0.840, 1.138]` → `[0.151, 0.840, 1.631]` | `U=[0.018, 0.983]`, `V=[0.013, 0.993]` | `2` (`[843, 1431]`) |
| **Lower** | `977` | `1,654` | `[-0.144, -0.175, -0.006]` → `[0.220, 0.175, 1.145]` | `U=[0.004, 0.996]`, `V=[0.014, 0.995]` | `0` |

- **说明**：`.llm` 中顶点索引与 UV 索引一一对应（`face_uv_indices == face_vertex_indices`）；`avatar_head.llm` 与 `avatar_upper_body.llm` 中存在少量（4 个与 2 个）官方历史遗留的零面积退化 UV 三角面，已在 `UVMappingEngine(..., skip_degenerate=True)` 中安全跳过处理。
