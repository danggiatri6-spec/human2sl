# HUMAN2SL 架构审查与独立引擎设计报告（HUMAN2SL_ARCHITECTURE_AUDIT）

> 审查日期：2026-12-06  
> 目标仓库：`https://github.com/danggiatri6-spec/human2sl`  
> 本地工作副本：`C:\Users\Administrator\.gemini\antigravity\scratch\human2sl`

---

## 一、仓库现状审计

### 1.1 Git 仓库与代码状态
对远程仓库 `https://github.com/danggiatri6-spec/human2sl` 执行 `git clone` 与 `git ls-remote origin` 后确认：
- **远程仓库当前为空仓库（0 个提交、0 个分支、0 个文件）**。
- 尚未存在 `package.json`、`pyproject.toml`、`requirements.txt`、`CMakeLists.txt`、入口脚本、核心模块、CI/CD 配置或测试资产。

### 1.2 功能实现状态分类清单

| 分类 | 模块 / 功能 | 当前状态说明 |
| :--- | :--- | :--- |
| **已经真实实现的功能** | 无 | 仓库为空，尚无任何已提交代码。 |
| **部分实现的功能** | 无 | 仓库为空。 |
| **尚未实现的功能** | Mesh / UV / Texture / Material / Skeleton / Weight / Morph / SL Export 八大引擎、实时 3D 预览、Windows 独立打包、自动化测试套件 | 均处于待建设状态，需从零按模块化架构搭建。 |
| **仅有接口或模拟实现的功能** | 无 | 仓库为空，无桩代码或假实现。 |
| **存在外部软件依赖的功能** | 无（尚未引入任何依赖） | 后续严禁引入 Blender / MakeHuman / DAZ Studio / Maya / 3ds Max 作为运行时依赖。 |

---

## 二、运行时外部依赖审计

- **当前外部进程调用**：无。
- **架构红线与合规约束**：
  1. 最终交付的 Windows 桌面程序**不得**调用 `blender.exe`、`makehuman.exe` 或任何外部 3D 软件的 CLI / Python API / 插件。
  2. 不要求用户在目标机器上安装 Python 环境、Blender、MakeHuman 或任何第三方 3D 建模软件。
  3. 允许使用开源基础数值/图形库（如 `numpy`、`scipy`、`trimesh`、`Pillow`、`PySide6`、`moderngl`、`pycollada` / 自研 XML Collada 生成器等），所有第三方库必须在 `pyproject.toml` 中锁定版本并明确开源许可证（MIT / BSD / LGPL-3.0 等商用/分发兼容许可）。
  4. 与 `slskin` 严格隔离：`human2sl` 不接入任何云端 AI 服务或自然语言接口，所有核心转换完全离线运行。

---

## 三、独立引擎架构设计

建议采用 **Python 3.11+ 核心计算引擎 + PySide6 (Qt6) 桌面 UI + ModernGL/OpenGL 实时 3D 视口** 的分层架构（核心层与 UI 层完全解耦，核心层可独立 CLI 运行与测试）：

```text
human2sl/
├── pyproject.toml
├── README.md
├── src/
│   └── human2sl/
│       ├── core/                   # 无 UI 依赖的纯离线转换引擎
│       │   ├── mesh_engine.py      # OBJ 解析/写出、拓扑检查、头身分离、颈部边界、重采样
│       │   ├── uv_engine.py        # MakeHuman UV -> SL UV 非线性映射、重叠/利用率分析
│       │   ├── texture_engine.py   # PNG/JPG/TGA 读写、UV 投影、多层融合、羽化与接缝修复 (1024/2048)
│       │   ├── material_engine.py  # MHMAT / MHCLO 解析与内部统一材质模型
│       │   ├── skeleton_engine.py  # 骨骼层级、Rest Pose、Bento 骨骼映射与兼容性校验
│       │   ├── weight_engine.py    # 顶点权重读取、自动计算、4 骨骼限制、归一化与颈部连续性
│       │   ├── morph_engine.py     # Morph Target 读取、映射、五官形状与头部变形数据验证
│       │   └── export_engine.py    # SL Collada (.dae) 独立生成器与 SL 上传规范校验
│       ├── specs/                  # 内置 SL 原生规范数据（可与未来共享规范库对齐）
│       │   ├── sl_uv_templates/    # SL Head / Upper / Lower UV 模板与分区掩码
│       │   └── sl_bento_rig.json   # 经验证的 SL Avatar + Bento 骨骼层级、命名与 Rest Pose
│       ├── preview/                # 独立实时 3D 预览模块 (Qt OpenGL / ModernGL)
│       │   └── viewport.py         # 旋转/缩放/平移、标准视角、线框/材质/骨骼/UV/接缝放大
│       └── app/                    # Windows 桌面端 UI（PySide6）
│           └── main_window.py
├── tests/
│   ├── fixtures/                   # 真实 MakeHuman 脱敏测试资产（OBJ/MHMAT/MHCLO/贴图）
│   └── ...                         # 各引擎单元测试与端到端导出校验测试
└── packaging/
    ├── pyinstaller.spec            # 独立单目录/单文件打包配置
    └── installer.iss               # Inno Setup Windows 安装包脚本
```

### 关键技术约束设计
1. **Mesh & UV 索引一致性**：内部 `MeshData` 显式分离并维护 `positions (V, 3)`、`normals (N, 3)`、`uvs (T, 2)` 及面索引三元组 `(v_idx, vt_idx, vn_idx)`，头身分离时同步重建映射表，杜绝索引错位或破面。
2. **真实几何驱动的 UV 与贴图转换**：基于 MakeHuman 拓扑与 SL UV 模板建立分段/重心坐标（Barycentric）或 TPS 非线性映射，在目标 UV 空间逐像素采样源贴图，并对颈部/接缝区域执行多尺度羽化与颜色匹配，支持 1024×1024 与 2048×2048 输出。
3. **SL Bento 骨骼与权重规范**：严格校验单顶点最大骨骼影响数（SL 规范上限 4 个）、权重和归一化（`sum == 1.0`）及骨骼名称白名单，颈部边界顶点采用平滑权重过渡。
4. **独立 Collada (`.dae`) 导出**：基于 `xml.etree.ElementTree` / `lxml` 直接生成符合 Collada 1.4.1 与 Second Life 上传器要求的 `.dae`（包含 `<library_geometries>`、`<library_controllers>` 蒙皮与逆绑定矩阵、`<library_visual_scenes>` 骨骼层级及材质贴图关联）。

---

## 四、现有模块复用清单

- 当前仓库为空，**暂无可复用的既有代码模块**。
- 优势：无需重构历史技术债，可直接按“核心引擎与 UI 分离 + 零外部 3D 软件依赖”的纯净架构起步。

---

## 五、缺失模块清单

| 编号 | 缺失模块 | 核心职责 |
| :--- | :--- | :--- |
| 1 | `Mesh Engine` | OBJ 读写、MakeHuman 资产解析、头身分离、颈部边界与拓扑修复 |
| 2 | `UV Engine` | MakeHuman UV → SL UV 非线性映射、UV 重叠检测与利用率分析 |
| 3 | `Texture Engine` | 纹理重采样、UV 投影、多层融合、羽化、头颈接缝修复（1024/2048） |
| 4 | `Material Engine` | MHMAT / MHCLO 解析与内部统一材质数据结构 |
| 5 | `Skeleton Engine` | 骨骼层级、Rest Pose、坐标变换、Bento 映射与兼容性校验 |
| 6 | `Weight Engine` | 权重读取/计算、归一化、4 骨骼影响限制、颈部连续性与变形检测 |
| 7 | `Morph Engine` | Morph Target 读取、映射、五官/头部变形数据与兼容性验证 |
| 8 | `SL Export Engine` | 自主 Collada (`.dae`) 生成、贴图关联与 SL 规范结构校验 |
| 9 | `3D Preview` | 独立 OpenGL 实时 3D 视口（多视角、线框/材质/骨骼/UV/头颈接缝检查） |
| 10 | `Packaging & CI` | PySide6 桌面入口、PyInstaller/Inno Setup 打包及 GitHub Actions 自动构建测试 |

---

## 六、分阶段开发计划（基于 Git 分支开发，保护 `main`）

1. **Phase 1：工程骨架与基础规范（`feat/project-bootstrap`）**
   - 初始化 `pyproject.toml`、目录结构、日志与异常体系、SL Bento 骨骼规范数据与基础 MakeHuman 测试夹具（Fixtures）。
2. **Phase 2：Mesh + Material + UV 核心管线（`feat/mesh-uv-material`）**
   - 实现 `Mesh Engine`（OBJ 读写、头身分离、索引一致性校验）、`Material Engine`（MHMAT/MHCLO 解析）与 `UV Engine`（MakeHuman → SL 非线性 UV 映射）。
3. **Phase 3：Texture 引擎与接缝修复（`feat/texture-engine`）**
   - 实现基于真实 UV 映射的贴图重采样、1024/2048 输出、多层羽化与头颈接缝融合。
4. **Phase 4：Skeleton + Weight + Morph + SL Export（`feat/rigging-export`）**
   - 实现 Bento 骨骼映射、权重归一化与 4 骨骼限制、Morph 数据处理、自主 Collada `.dae` 导出与合规校验器。
5. **Phase 5：独立 3D 预览与桌面 UI（`feat/desktop-preview`）**
   - 搭建 PySide6 + ModernGL 实时 3D 预览（多视角、头身独立开关、线框/材质/骨骼/贴图切换、头颈放大检查）。
6. **Phase 6：独立 Windows 打包与无环境验收（`feat/windows-packaging`）**
   - 使用 PyInstaller + Inno Setup 生成独立 `.exe` 安装包，在无 Python / 无 Blender / 无 MakeHuman 的纯净 Windows 环境完成全流程验收。

---

## 七、自动化测试计划

1. **单元测试（`pytest`）**：
   - `Mesh`：顶点/UV/法线索引完整性、头身分离后顶点数与面片守恒、非流形/孤立点检测。
   - `UV`：映射坐标越界检查（`[0, 1]`）、UV 重叠率与有效覆盖率统计。
   - `Texture`：1024/2048 输出尺寸、Alpha 通道与接缝区域色差阈值检查。
   - `Weight`：单顶点影响骨骼数 `<= 4`、权重和误差 `< 1e-5`、骨骼名称与 SL Bento 白名单 100% 匹配。
   - `Export`：生成 `.dae` 的 XML Schema 校验、几何/控制器/场景节点完整性检查。
2. **无外部进程合规测试**：
   - 测试运行期间监控 `subprocess` / `os.system` / `Popen`，断言零外部 3D 软件（Blender/MakeHuman 等）进程启动。
3. **端到端回归测试**：
   - 使用真实 MakeHuman 测试资产跑通 `导入 -> 转换 -> 导出 .dae + 贴图` 全链路，校验输出文件可被独立加载。

---

## 八、独立 Windows 打包方案

1. **运行环境**：Python 3.11 + PySide6（Qt6）+ ModernGL + NumPy/SciPy/Pillow/Trimesh。
2. **打包工具**：
   - 第一层：**PyInstaller**（`onedir` 模式收集完整运行库、Qt 插件、OpenGL 着色器与内置 `specs/` 规范数据，避免单文件启动慢与杀毒误报）。
   - 第二层：**Inno Setup**（生成标准 Windows 安装向导 `.exe`，支持开始菜单快捷方式、卸载程序与文件关联）。
3. **交付验证**：在未安装 Python、Blender、MakeHuman 的 Windows 沙盒/虚拟机中验证安装、启动、导入、预览与导出全流程离线可用。
