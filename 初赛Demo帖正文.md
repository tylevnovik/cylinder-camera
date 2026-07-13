【标签】硬件交互

【标题】【硬件交互赛道】柱面标签扫描器（Cylinder Label Scanner）

---

## 0. 先和大家打个招呼吧 👋

**你是谁**：一名 Android 开发者，平时主要做图像处理和计算机视觉相关的工作。

**你是怎么用 TRAE 把 Demo 做出来的**：

这个想法在我脑子里盘了很久——柱面标签拍照会变形，OCR 读不出来，但市面上的扫描 App 都只管平面文档。我会写 Android，但从"有个想法"到"跑通一个完整 MVP"，中间隔着太多零碎的活：搭工程骨架、写相机预览、调 OpenCV、设计选区交互、做结果页……一个人扛全栈，很容易卡在某个环节就放弃了。

用 TRAE 最大的感受是：**它让我能专注在"我要解决什么问题"，而不是"下一步该写哪个文件"**。我把柱面反投影的数学原理讲给它听，它直接帮我落地成可测试的 Kotlin 代码；我描述"拼接结果有蓝偏"这种模糊症状，它能定位到 RGB 增益补偿并给修复方案。最让我意外的是逐帧几何检测那一步——我发现固定几何假设会让拼接错位，本来以为要自己重新设计算法，结果把症状和诊断数据喂给 TRAE，它协助我跑通了"逐帧检测 + 中位数替换 + 时序平滑"的完整方案，还生成了诊断脚本量化验证效果。

一个人 + TRAE，一个月内从需求文档到可运行 App，全程对话式开发。这不是"AI 替我写代码"，而是"我把脑子里的方案讲出来，TRAE 帮我快速落地并验证"。

---

## 1. Demo 简介

**是什么**：一款 Android 原生 App，把手机变成"柱面扫描仪"。对着圆柱瓶罐拍一张或多张，App 用柱面反投影 + NCC 多帧配准算法，把弯曲的标签展开成规则长方形，OCR 友好、肉眼可读。

**面向谁**：实验室研究人员（试剂瓶标签归档）、仓库与物流人员（物料桶扫码）、医药/食品从业者（瓶身信息核验）、收藏爱好者（包装标签数字化）。

**主要功能**：

1. **单张柱面展开**——拍一张照片，四点选区 + 弧覆盖角度滑杆，一键反投影成平面图，支持柱面展开和透视拉正两种模式。

   ![应用首页](submit-home.png)

   *应用首页：Logo + 标语"手机一拍，圆柱变平" + 三个功能卡片入口*

2. **360° 环面扫描**——固定手机、缓慢旋转瓶身，多帧采集 + 实时角度环可视化，相邻帧用 NCC 配准得到真实旋转角，变重叠羽化拼接成完整长图。

   ![拍摄页](submit-camera.png)

   *相机页：CameraX 实时预览 + 辅助线 + 清晰度/曝光评分（清晰度 312 / 曝光 0.27）+ 拍照按钮*

   ![环面扫描页](submit-scan.png)

   *环面扫描页：多帧采集界面，含角度环可视化引导*

3. **相册样张回归**——可导入已有照片，复用同一套选区与展开流程，方便离线验证算法。

   ![相册导入](submit-import.png)

   *相册导入：通过系统 Photo Picker 选择已有样张*

---

## 2. Demo 创作思路

**灵感来源**：在实验室和仓库管理场景中，瓶罐表面标签弯曲严重，直接拍照后两侧文字变形率高达 30%–50%，OCR 识别失败率高。市面上的文档扫描 App 只处理平面文档，对柱面无能为力；专用柱面扫描仪数千元起，普通用户和小实验室难以承担。

**痛点**：
- 文字变形不可读，肉眼辨识困难
- 主流 OCR 对弯曲文字识别率不足 40%
- 专用设备成本高、不便携
- 手动 Photoshop 拼接单次耗时 10 分钟以上

**取舍判断**：
- **不拼全自动识别**：瓶身可能反光、标签可能透明、背景复杂，纯全自动容易翻车。MVP 走"半自动 + 用户可调"路线，保证结果可用。
- **算法用纯 Kotlin + OpenCV 实现**：避开 native 编译复杂度，便于在 TRAE 中迭代和验证。
- **多帧走"窄弧条带 + NCC"而非"特征点匹配"**：纯色标签缺少特征点，NCC 对亮度域配准更鲁棒。

---

## 3. Demo 体验地址

硬件交互赛道，以演示视频替代在线体验：

- **B 站演示视频**：【占位 - 发布后填入链接】
- **GitHub 源码**：【占位 - 可选公开仓库链接】

视频内容（参照 `docs/demo_video_storyboard.md` 分镜脚本）：痛点引入 → 单张柱面展开 → 360° 环面扫描 → before/after 对比，时长约 50 秒。

---

## 4. TRAE 实践过程

整个项目从需求文档到算法实现、UI 打磨，全程在 TRAE IDE 中通过对话式开发完成。以下按关键迭代路径展示开发过程。

### 4.1 关键迭代路径

**① MVP 搭建**——从需求文档生成项目骨架（CameraX + OpenCV 4.12 + Kotlin），跑通"拍照 → 选区 → 展开 → 保存"核心路径。

- 产物：`docs/plans/2026-06-14-cylinder-label-scanner-mvp.md`（TRAE 生成的 TDD 实施计划）

**② 弧面合成管线**——把单张展开改造为多帧管线：每帧用 `ArcStripCore` 在 ±θ_half 窗口提取真实弧长条带；`StripAlignerCore.align` 在 [-searchRange, +searchRange] 像素上滑窗 NCC；`StripCore.stitchWithOffsets` 按实测偏移量做羽化拼接；累计角度 ≥ 0.95·2π 时裁剪闭合为 360° 展开图。

- 产物：`docs/plans/2026-06-24-multi-frame-arc-synthesis.md`（弧面合成 TDD 计划，含 offset 语义定义与 Task 拆解）

![全景拼接结果](samples/offline_stitch/panorama.jpg)

*关键步骤截图 1：38 帧弧面条带拼接为 1134×1710 全景图，累计角度 391.7°，成功闭合*

**③ 逐帧几何检测**（修一个大坑）——初期用"固定圆柱几何假设"，物体/相机稍有漂移，整条拼接就错位。诊断发现 centerX 漂移 std 369px、radius std 340px。改为每帧 `CylinderEdgeDetector.detectPerFrame()`，MAD>3σ 用中位数替换，5 帧时序平滑。

![逐帧几何漂移诊断](samples/diag_geometry_drift/geometry_per_frame.jpg)

*关键步骤截图 2：逐帧几何检测诊断图——centerX/radius 漂移可视化，定位固定几何假设的失效原因*

![漂移趋势图](samples/diag_geometry_drift/drift_plot.jpg)

*centerX 与 radius 逐帧漂移曲线，修复后 cx 漂移 369px→28px，平均置信度 0.876→0.904*

**④ 2D NCC 配准**——1D NCC（仅 X 方向）导致竖直方向漂移和模糊，改为 2D NCC（X+Y），并加假匹配抑制（重复纹理场景的局部错位和鬼影问题大幅缓解）。

![帧对配准诊断](samples/pair_alignment_diag/contact_sheet.jpg)

*关键步骤截图 3：37 对相邻帧的 NCC 配准结果，每对标注 offset_x 与置信度，多数置信度 > 0.85*

**⑤ RGB 增益补偿移除**——初期为了均衡多帧亮度做了 RGB 增益补偿，结果出现蓝偏。诊断后移除补偿，保留原始颜色，蓝偏消失。

![裁剪与色彩诊断](samples/offline_stitch/comparison_before_after.jpg)

*关键步骤截图 4：before/after 对比——左侧原始拼接 vs 右侧修复色彩与裁剪后的结果*

**⑥ 编辑页选区与展开**——用户拍照后进入编辑页，可拖动四角选区、切换柱面展开/透视拉正模式、调节弧覆盖角度，实时显示几何参数。

![编辑页选区](submit-edit.png)

*关键步骤截图 5：编辑页——四角选区 + 几何参数（centerX 696, radius 448, 弧角 168°）+ 弧覆盖角度滑杆 + 生成按钮*

**⑦ 结果页 before/after 对比**——生成展开图后，结果页提供原图/展开/对比三种查看模式，可保存到相册或系统分享。

![结果页对比](submit-result.png)

*关键步骤截图 6：结果页——原图（弯曲）+ 展开（平直）+ 结果尺寸 1313×240*

![对比模式](submit-result-compare.png)

*对比模式：左侧原图弯曲标签 vs 右侧展开后平直标签，肉眼可见的矫正效果*

### 4.2 关键 Session ID

以下为开发过程中关键任务的对话 Session ID（双击 TRAE 对话可复制）：

> **如何获取**：在 TRAE IDE 中，双击对应会话的标题栏即可复制 Session ID。以下为关键任务对应的会话，请填入实际 ID。

- **Session ID 1**（MVP 搭建）：【占位 - 双击 TRAE 中"项目骨架/CameraX 集成"相关会话复制 ID】
- **Session ID 2**（多帧弧面合成）：【占位 - 双击 TRAE 中"ArcStripCore/NCC 配准"相关会话复制 ID】
- **Session ID 3**（逐帧几何检测修复）：【占位 - 双击 TRAE 中"几何漂移诊断/detectPerFrame"相关会话复制 ID】
- **Session ID 4**（2D NCC + RGB 补偿移除）：【占位 - 双击 TRAE 中"2D NCC/蓝偏修复"相关会话复制 ID】
- **Session ID 5**（外围 UI 包装）：【占位 - 双击 TRAE 中"首页 UI/Logo/结果对比页"相关会话复制 ID】

### 4.3 离线验证脚本

为保证算法可量化评估，TRAE 协助生成了一系列诊断脚本（位于 `tools/`）：

- `diagnose_geometry_drift.py`——逐帧几何漂移诊断
- `diagnose_2d_alignment.py`——2D NCC 配准质量诊断
- `diagnose_trim_and_color.py`——裁剪策略与色彩诊断
- `offline_stitch_samples.py`——样张回归，输出含 `metrics.json` + `panorama_annotated.jpg`

所有诊断输出都保留在 `samples/` 下作为开发轨迹证据。关键指标（来自 `samples/offline_stitch/metrics.json`）：

| 指标 | 数值 |
|------|------|
| 帧数 | 38 |
| 条带尺寸 | 180×1680 |
| 累计角度 | 391.7° / 360°（已闭合） |
| 平均置信度 | 0.876 |
| 平均步进 | 10.6° |
| 全景图尺寸 | 1134×1710 |
| 低置信度对 | 无 |

![带标注的全景图](samples/offline_stitch/analysis/panorama_annotated.jpg)

*带角度标注的 360° 全景展开图，每帧步进与配准置信度可视化*

---

## 5. 经验总结与开发心得

**踩过的坑**：

1. **固定几何假设害死人**——初期假设圆柱中心线和半径全扫描不变，结果物体稍有漂移整条拼接错位。改为逐帧检测 + 中位数替换 + 时序平滑后才稳定。
2. **1D NCC 不够**——只做 X 方向配准导致竖直方向累积漂移，拼接结果上下模糊。加 Y 方向变成 2D NCC 后清晰度明显提升。
3. **RGB 增益补偿帮倒忙**——本意是均衡多帧亮度差，结果引入蓝偏。移除后保留原始颜色反而更好。
4. **OpenCV Stitcher 不适用**——SCANS 模式默认 2D 平面拼接，输出非线性 1D 条带，不适合柱面环绕场景。最终自研弧面条带 + NCC 管线。

**TRAE 的价值**：

- 从需求文档直接生成 TDD 实施计划（`docs/plans/`），每个 Task 都有明确的文件清单、失败测试、实现步骤，大幅减少"不知道下一步写什么"的卡顿。
- 算法迭代时，TRAE 能同时维护 Python 诊断脚本和 Kotlin 实现，保持两边一致。
- 踩坑后描述症状（如"拼接结果有蓝偏"），TRAE 能快速定位到 RGB 增益补偿并给出修复方案。

---

## 5. 对应的报名审核通过的帖子链接

【占位 - 填入社区报名帖 URL】

---

**技术栈**：Kotlin · CameraX · OpenCV 4.12 · Android SDK 34 · Coroutines · Min SDK 26

**已实现功能清单**：
- CameraX 实时预览、拍照、闪光灯、点按对焦/测光、AE/AWB 锁定
- 拍摄辅助线（中心线、左右边界、上下边界）
- 四角独立选区编辑，支持拖动角点和边线
- 两种生成模式：透视拉正（单应矩阵）、柱面展开（弧长反投影）
- OpenCV 自动标签四角检测
- 实时图像质量分析（清晰度、曝光评分）
- 多帧环面扫描：窄弧条带提取 + 2D NCC 配准 + 变重叠羽化 + 闭合裁剪 + 实时角度环引导
- 逐帧圆柱几何检测 + 异常帧中位数替换 + 5 帧时序平滑
- 结果 before/after 对比、保存到相册、系统分享

---

<!-- 截图上传清单（发帖时删掉此注释）：

== 应用 UI 截图（模拟器实机运行）==
1. submit-home.png              → 首页（Logo + 标语 + 三个功能卡片）
2. submit-camera.png            → 相机页（预览 + 辅助线 + 清晰度312/曝光0.27 + 拍照按钮）
3. submit-scan.png             → 环面扫描页（多帧采集 + 角度环引导）
4. submit-import.png            → 相册导入（系统 Photo Picker）
5. submit-edit.png              → 编辑页（四角选区 + centerX696/radius448/弧角168° + 滑杆 + 生成按钮）
6. submit-result.png            → 结果页（原图 + 展开 + 尺寸1313×240）
7. submit-result-compare.png    → 对比模式（before/after 并排展示）
8. submit-result-expanded.png   → 展开模式（纯展开结果全屏查看）

== 算法证据截图（离线诊断输出）==
9.  samples/offline_stitch/panorama.jpg                    → 38帧全景拼接结果
10. samples/diag_geometry_drift/geometry_per_frame.jpg     → 逐帧几何漂移诊断
11. samples/diag_geometry_drift/drift_plot.jpg             → 漂移趋势曲线
12. samples/pair_alignment_diag/contact_sheet.jpg          → 37对NCC配准诊断
13. samples/offline_stitch/comparison_before_after.jpg    → 拼接before/after对比
14. samples/offline_stitch/panorama_annotated.jpg         → 带标注的全景展开图
-->
