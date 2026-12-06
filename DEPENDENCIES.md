# 第三方依赖清单（human2sl）

`human2sl` 严禁将 Blender、MakeHuman、DAZ Studio、Maya、3ds Max 或任何外部 3D 建模软件作为运行时依赖。以下仅列出轻量级基础库与开发/打包工具：

| 依赖包 | 用途 | 许可证 | 是否为运行时依赖 |
| :--- | :--- | :--- | :--- |
| `numpy` | 网格顶点、UV 坐标、纹理像素与权重矩阵数值计算 | BSD-3-Clause | 是（随安装包内置） |
| `Pillow` | PNG / JPG / TGA 纹理读取、写出与基础图像操作 | HPND (MIT-style) | 是（随安装包内置） |
| `PySide6` | Windows 独立桌面 UI 与 `QOpenGLWidget` 视口宿主 | LGPL-3.0 | 是（随安装包内置） |
| `PyOpenGL` | 独立 3D 预览 OpenGL 渲染调用 | BSD-3-Clause | 是（随安装包内置） |
| `pytest` | 自动化单元测试与冒烟测试 | MIT | 否（仅开发/CI） |
| `pyinstaller` | 打包独立 Windows 可执行程序 | GPL-2.0 with Bootloader Exception | 否（仅构建/打包） |
