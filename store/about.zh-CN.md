## 多图形接口显卡跑分与完整指令覆盖测试

大多数掌机不管显卡每秒能画 61 帧还是 300 帧，屏幕上都锁在 60 帧。显卡跑分在离屏 **4-FBO 环链** 中执行，支持按 **L1 / R1** 一键切换 **GLES 2.0**、**GLES 3.0** 与 **Vulkan 1.x**，并在独立子进程中隔离每一项测试——哪怕驱动崩溃或 GPU 卡死，也不会导致主界面闪退。

## 双套件：Basic 6 项 + Full 13 组 46 项

- **Basic 基准跑分（6 项）**：像素填充、片元算力、3D 几何、2D 批提交、纹理带宽与综合场景（另测屏幕原生分辨率平均帧率与 1% 低帧）。
- **Full 覆盖与吞吐（13 组 46 项）**：全面覆盖 FP32 超越函数、2×2 发散分支与动态循环、嵌套函数 `inout`/结构体、三目与短路隔离、GLSL 预处理与宏展开、32 位整数与位运算、4 KiB `std140` UBO 与 64 骨骼蒙皮、8 单元多采样器/NPOT、多纹理格式与 Swizzle、显式 LOD/数组/立方体贴图、分离混合方程、双面模板与裁剪、Discard Early-Z 与导数、4-MRT 与 Blit、TBDR Keep-Load、硬件实例化、32 位索引图元重启、帧缓冲回读/Subpass 非线性混合、子矩形链式拷贝、常量色与双源混合真实回退、12-Pass 引擎多目标帧图、帧缓冲到纹理的图集子矩形回拷与仅写 RGB 的裁剪混合、流式动态顶点多 Draw 、高寄存器压力超级着色器、80 个同时存活寄存器、4× MSAA 解析、硬件 ETC2 + ASTC 采样、3D/数组/立方体纹理与阴影贴图 PCF、计算着色器 SSBO 与图像写入，以及程序管线、数组纹理逐层更新、多重采样纹理、间接绘制、遮挡查询与纹素缓冲。
- **API 命令逐个验证**：OpenGL ES 2.0 的 142 个、ES 3.1 的 314 个、Vulkan 1.0 的 137 个命令全部实际调用一遍并核对效果，缺了哪个、错在哪里，都会列出名字。

每项测试都会用 CPU 精确公式校验像素并验证 4-FBO 环链防作弊。失败项会直接给出出错像素坐标、崩溃信号（如 `SIGSEGV`）或超时阶段。

## 跨 API、跨驱动与跨设备对比

成绩保存为 Schema v2 JSON 文件（质子 OS 掌机同步保存到主目录的 **Gizlet GPU Bench** 文件夹）。在 **成绩与对比** 中按 **L1 / R1** 按 API 筛选，按 **X** 查看逐项对比（高亮 `CRASH→PASS`、`REGRESSED`、出错像素坐标与性能百分比）。

**热稳定性压测** 连续满载运行并绘制帧率与温度曲线，观察发热降频情况。

## 小提示

- 按 **L1 / R1** 在 **GLES 2.0**、**GLES 3.0** 和 **Vulkan** 之间切换；不可用的接口会直接显示原因，绝不崩溃。
- 在成绩页按 **X** 可展开查看像素误差与子进程诊断日志。
- 按 **Select** 切换中文和英文。

## 致谢

使用 [raylib](https://www.raylib.com/)、[rayui](https://github.com/gizlet/rayui)、[naga](https://github.com/gfx-rs/wgpu) 和 [gizlet-device-input](https://github.com/gizlet/device-input) 制作。源代码：[github.com/gizlet/gpu-bench](https://github.com/gizlet/gpu-bench)（MIT）。
