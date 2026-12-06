# human2sl

完全独立运行的 Windows 本地桌面软件，用于将 MakeHuman 资产离线转换为 Second Life（SL）兼容的 Mesh、Skin Texture、UV、Skeleton 与 Collada 资产。

## 架构约束
- **完全离线独立运行**：不依赖 Blender、MakeHuman、DAZ Studio、Maya、3ds Max 或云端 AI 服务。
- **核心与 UI 分离**：`human2sl.core` 零 UI 依赖，可独立测试与 CLI 调用。

## 目录结构
- `src/human2sl/core/`：Mesh / UV / Texture / Material / Skeleton / Weight / Morph / SL Export 引擎与统一数据结构
- `src/human2sl/specs/`：SL 规范常量与未来共享规范接口
- `src/human2sl/io/`：MakeHuman 导入接口与 SL 导出接口
- `src/human2sl/preview/`：PySide6 + OpenGL 独立实时 3D 视口
- `src/human2sl/app/`：Windows 桌面主窗口与程序入口
- `tests/`：自动化单元测试、架构合规测试与无头 UI 冒烟测试
- `packaging/`：PyInstaller Windows 独立打包配置与构建脚本

## 快速运行与打包
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m human2sl.app.main
.\packaging\build_windows.ps1
```
