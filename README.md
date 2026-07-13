# Cylinder Label Scanner

安卓柱面标签扫描器 MVP。应用用于拍摄圆柱体表面的标签内容，并将选区展开为长方形图片。

## 功能

- CameraX 实时预览、拍照、闪光灯控制、点按对焦/测光、AE/AWB 锁定开关（设备支持时生效）
- 相册导入测试：可直接导入系统相机拍好的样张，复用同一套选区和展开流程
- 拍摄辅助线：中心线、左右边界、上下边界
- 单张图片编辑：拖动标签上下左右边界与圆柱中心线
- 两种生成模式：
  - 透视拉正：四点矩形区域拉正，不做柱面展开
  - 柱面展开：按可见弧段估算半径和角度范围，并支持展开强度/弧线补偿微调
- 图像质量分析：清晰度评分、曝光评分
- 结果预览、保存到系统相册、系统分享
- 手动环面扫描：多帧采集、帧列表删除、弧感知条带提取、NCC 帧间配准、变重叠羽化拼接、闭合裁剪与实时角度引导

## 如何运行

1. 用 Android Studio 打开本目录。
2. 确认 Android SDK 已安装，当前 `local.properties` 指向：

   ```properties
   sdk.dir=C:/Users/blmpt/AppData/Local/Android/Sdk
   ```

3. 构建：

   ```powershell
   .\gradlew.bat :app:assembleDebug
   ```

4. 单元测试：

   ```powershell
   .\gradlew.bat :app:testDebugUnitTest
   ```

5. 用本地样张跑柱面展开算法回归：

   ```powershell
   python tools\offline_unwrap_samples.py
   ```

   输出位于 `samples/offline_unwrap/`，包括每张样张的选区预览、平面裁切、旧公式、当前公式和 `metrics.json`。

6. 安装到已连接设备：

   ```powershell
   .\gradlew.bat :app:installDebug
   ```

## 当前实现范围

第一阶段 MVP 的核心路径已经实现：打开相机或导入样张、进入编辑页、手动选区、选择透视拉正或柱面展开、生成结果、保存/分享。

第二阶段已升级为弧面合成管线：每帧通过窄弧窗提取真实弧长条带（与单张展开共用 `ArcUnwrapCore` 内核），相邻帧用 NCC 配准得到弧长像素偏移，变重叠羽化拼接成全景图；累计角度达到 2π 时自动闭合裁剪为 360° 展开图。扫描时实时显示已覆盖角度与每步步进。

## 多帧弧面合成算法

管线位于 `app/src/main/java/com/cylinder/camera/vision/core/`，纯 Kotlin、JVM 可测：

1. `ArcStripCore.extract` — 每帧用 `ArcUnwrapCore` 在 ±θ_half 窗口内采样，输出宽度 = `radius * 2θ_half`（真实弧长，无缩放）。
2. `StripAlignerCore.align` — 在 `[-searchRange, +searchRange]` 像素上滑窗 NCC（亮度域，对曝光漂移鲁棒），返回偏移 + 置信度。`offset / radius` 即本步旋转角。
3. `StripCore.stitchWithOffsets` — 按每对实测偏移量 feather-blend，输出宽度 = 真实覆盖弧长。
4. `PanoramaBuilder.build` — 编排上述三步，累计角度 ≥ 0.95·2π 时裁剪到 `2π·radius` 输出闭合环面。

`PanoramaBuilderFacade` 提供 Bitmap 入口；`MainActivity.showMultiScanScreen` 接入实时角度引导。

## 已知限制

- 柱面展开仍是可见弧段反投影，不包含完整相机标定或自动边缘检测。
- 单张展开只能拉平当前照片里看得见的弧面；细圆柱单张信息不足时需用多帧扫描补足。
- 编辑页上下边界目前是直线矩形，不支持曲线拟合。
- 多帧扫描的圆柱几何（centerX/radius/上下边界）目前用图像中心默认估计，尚未做手动标定 UI；NCC 配准对几何误差有一定容忍度。
- NCC 为纯 Kotlin 实现，离线拼接够用；若实时引导出现卡顿，后续替换为 native NEON 实现（接口不变）。
- 无曝光补偿、无首尾接缝自动选择（闭合时仅做尾部裁剪）。
- AE/AWB 锁定通过 Camera2Interop 下发，具体效果取决于设备相机能力。
- 大图处理会限制最长边到 2400 像素，以降低 OOM 风险。

## 后续 TODO

- 多帧扫描的手动几何标定 UI（拖动中心线/半径/上下边界）
- 自动检测圆柱左右轮廓与标签边界
- 支持曲线边界与更多控制点
- 多帧条带曝光补偿、首尾接缝自动选择
- 可选 native NEON NCC（`cylinder_align.so`）替换纯 Kotlin 实现
- 可选 OpenCV 后端 / ORB 特征点配准
- 扫描历史管理与批量导出
