package com.cylinder.camera

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.PointF
import android.graphics.RectF
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.cylinder.camera.camera.CameraController
import com.cylinder.camera.camera.FrameQuality
import com.cylinder.camera.data.ScanFrame
import com.cylinder.camera.storage.ImageSaver
import com.cylinder.camera.ui.EditImageView
import com.cylinder.camera.ui.EditSelection
import com.cylinder.camera.ui.GuideOverlayView
import com.cylinder.camera.vision.CylinderParams
import com.cylinder.camera.vision.CylinderUnwrapper
import com.cylinder.camera.vision.ImageQualityAnalyzer
import com.cylinder.camera.vision.PerspectiveCorrector
import com.cylinder.camera.vision.StripExtractor
import com.cylinder.camera.vision.StripStitcher
import com.cylinder.camera.vision.core.CylinderProjectionEstimator
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {
    private var cameraController: CameraController? = null
    private var pendingCameraAction: (() -> Unit)? = null
    private var pendingSaveAction: (() -> Unit)? = null
    private var capturedBitmap: Bitmap? = null
    private val scanFrames = mutableListOf<ScanFrame>()

    private val requestCameraPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                pendingCameraAction?.invoke()
            } else {
                showPermissionDenied()
            }
            pendingCameraAction = null
        }

    private val requestSavePermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                pendingSaveAction?.invoke()
            } else {
                toast("没有存储权限，无法保存到相册")
            }
            pendingSaveAction = null
        }

    private val importImageLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            if (uri != null) importImage(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        showHome()
    }

    override fun onDestroy() {
        stopCamera()
        super.onDestroy()
    }

    private fun showHome() {
        stopCamera()
        val root = verticalRoot()
        root.gravity = Gravity.CENTER_HORIZONTAL
        root.setPadding(dp(24), dp(32), dp(24), dp(24))

        root.addView(title("柱面标签扫描器"))
        root.addView(body("拍摄圆柱瓶身标签，并展开成规则长方形图片。"))
        root.addView(spacer(24))

        root.addView(primaryButton("单张柱面展开") { showCaptureScreen() })
        root.addView(spacer(12))
        root.addView(primaryButton("从相册导入测试") { importImageLauncher.launch("image/*") })
        root.addView(spacer(12))
        root.addView(primaryButton("环面扫描（手动多帧）") { showMultiScanScreen() })
        root.addView(spacer(24))
        root.addView(
            body(
                "MVP 已覆盖：CameraX 预览/拍照、辅助线、手动选区、透视矫正、柱面展开、相册保存、分享、多帧条带拼接。",
            ),
        )

        setContentView(root)
    }

    private fun importImage(uri: Uri) {
        lifecycleScope.launch {
            try {
                toast("正在读取图片...")
                val bitmap = withContext(Dispatchers.IO) {
                    decodeBitmapFromUri(uri)
                }
                capturedBitmap = bitmap
                showEditScreen(bitmap)
            } catch (error: Throwable) {
                toast("导入失败：${error.message ?: "无法读取图片"}")
            }
        }
    }

    private fun decodeBitmapFromUri(uri: Uri): Bitmap {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(contentResolver, uri)
            return ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.isMutableRequired = false
            }
        }
        return contentResolver.openInputStream(uri).use { stream ->
            BitmapFactory.decodeStream(stream) ?: error("无法解码图片")
        }
    }

    private fun showPermissionDenied() {
        stopCamera()
        val root = verticalRoot()
        root.gravity = Gravity.CENTER
        root.setPadding(dp(24), dp(24), dp(24), dp(24))
        root.addView(title("需要相机权限"))
        root.addView(body("请授予相机权限后继续拍摄瓶身标签。"))
        root.addView(spacer(18))
        root.addView(primaryButton("重新请求权限") { showCaptureScreen() })
        root.addView(spacer(12))
        root.addView(secondaryButton("返回首页") { showHome() })
        setContentView(root)
    }

    private fun showCaptureScreen() {
        ensureCameraPermission {
            stopCamera()
            val root = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
            val previewView = PreviewView(this).apply {
                scaleType = PreviewView.ScaleType.FILL_CENTER
            }
            root.addView(previewView, matchFrame())
            root.addView(GuideOverlayView(this), matchFrame())

            val qualityText = overlayText("清晰度 --  曝光 --")
            root.addView(
                qualityText,
                FrameLayout.LayoutParams(wrap(), wrap(), Gravity.TOP or Gravity.CENTER_HORIZONTAL).apply {
                    topMargin = dp(18)
                },
            )

            val backButton = overlayButton("返回") { showHome() }
            root.addView(
                backButton,
                FrameLayout.LayoutParams(wrap(), wrap(), Gravity.TOP or Gravity.START).apply {
                    topMargin = dp(14)
                    leftMargin = dp(14)
                },
            )

            val torchButton = overlayButton("闪光灯") {
                val enabled = cameraController?.toggleTorch() == true
                toast(if (enabled) "闪光灯已开启" else "闪光灯已关闭")
            }
            root.addView(
                torchButton,
                FrameLayout.LayoutParams(wrap(), wrap(), Gravity.TOP or Gravity.END).apply {
                    topMargin = dp(14)
                    rightMargin = dp(14)
                },
            )

            val lockButton = overlayButton("AE/WB锁") {
                val enabled = cameraController?.toggleExposureAndWhiteBalanceLock() == true
                toast(if (enabled) "已锁定曝光/白平衡" else "已解除曝光/白平衡锁定")
            }
            root.addView(
                lockButton,
                FrameLayout.LayoutParams(wrap(), wrap(), Gravity.TOP or Gravity.END).apply {
                    topMargin = dp(64)
                    rightMargin = dp(14)
                },
            )

            val prompt = overlayText("请让瓶身保持竖直，并尽量让标签位于画面中央。\n拍摄时避免强反光。")
            root.addView(
                prompt,
                FrameLayout.LayoutParams(match(), wrap(), Gravity.BOTTOM).apply {
                    leftMargin = dp(20)
                    rightMargin = dp(20)
                    bottomMargin = dp(96)
                },
            )

            val captureButton = overlayButton("拍照") { }
            root.addView(
                captureButton,
                FrameLayout.LayoutParams(dp(132), dp(56), Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply {
                    bottomMargin = dp(28)
                },
            )

            setContentView(root)
            val controller = CameraController(this, previewView) { quality ->
                qualityText.text = "清晰度 ${quality.sharpness.roundToInt()}  曝光 ${"%.2f".format(quality.exposure)}"
            }
            cameraController = controller
            previewView.setOnTouchListener { _, event ->
                if (event.action == MotionEvent.ACTION_UP) {
                    controller.focusAt(event.x, event.y)
                    toast("已对焦/测光")
                }
                true
            }
            captureButton.setOnClickListener {
                captureButton.isEnabled = false
                captureButton.text = "处理中..."
                controller.takePicture(
                    onResult = { bitmap ->
                        capturedBitmap = bitmap
                        showEditScreen(bitmap)
                    },
                    onError = { error ->
                        captureButton.isEnabled = true
                        captureButton.text = "拍照"
                        toast("拍照失败：${error.message ?: "未知错误"}")
                    },
                )
            }
            controller.start { error -> toast("相机启动失败：${error.message ?: "未知错误"}") }
        }
    }

    private fun showEditScreen(bitmap: Bitmap) {
        stopCamera()
        val root = verticalRoot()
        val topBar = horizontalBar()
        topBar.addView(secondaryButton("返回拍摄") { showCaptureScreen() }, weightParams(1f))
        topBar.addView(secondaryButton("首页") { showHome() }, weightParams(1f))
        root.addView(topBar)

        val editor = EditImageView(this, bitmap)
        root.addView(editor, LinearLayout.LayoutParams(match(), 0, 1f))

        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(10), dp(14), dp(14))
            setBackgroundColor(Color.rgb(27, 34, 41))
        }
        val modeGroup = RadioGroup(this).apply {
            orientation = RadioGroup.HORIZONTAL
            setPadding(0, 0, 0, dp(8))
        }
        val cylinderButton = RadioButton(this).apply {
            id = View.generateViewId()
            text = "柱面展开"
            setTextColor(Color.WHITE)
            isChecked = true
        }
        val perspectiveButton = RadioButton(this).apply {
            id = View.generateViewId()
            text = "透视拉正"
            setTextColor(Color.WHITE)
        }
        modeGroup.addView(cylinderButton)
        modeGroup.addView(perspectiveButton)
        controls.addView(modeGroup)

        val debugText = body("")
        controls.addView(debugText)
        val arcLabel = body("")
        val curveLabel = body("")
        val arcSeek = SeekBar(this).apply {
            max = 100
            progress = 96
        }
        val curveSeek = SeekBar(this).apply {
            max = 100
            progress = 40
        }
        controls.addView(arcLabel)
        controls.addView(arcSeek)
        controls.addView(curveLabel)
        controls.addView(curveSeek)
        fun currentSideCoverage(): Float = 0.72f + arcSeek.progress / 100f * 0.28f
        fun currentCurve(): Float = curveSeek.progress / 100f * 0.30f
        fun refreshDebug(selection: EditSelection = editor.selection) {
            val rect = selection.rect
            val mode = if (modeGroup.checkedRadioButtonId == cylinderButton.id) "柱面" else "透视"
            arcLabel.text = "展开强度：${"%.2f".format(currentSideCoverage())}（越大，侧边拉开越明显）"
            curveLabel.text = "弧线补偿：${"%.2f".format(currentCurve())}（修正上下横线弯曲）"
            val cylinderControlsVisible = mode == "柱面"
            arcLabel.visibility = if (cylinderControlsVisible) View.VISIBLE else View.GONE
            arcSeek.visibility = if (cylinderControlsVisible) View.VISIBLE else View.GONE
            curveLabel.visibility = if (cylinderControlsVisible) View.VISIBLE else View.GONE
            curveSeek.visibility = if (cylinderControlsVisible) View.VISIBLE else View.GONE
            if (mode == "柱面") {
                val estimate = CylinderProjectionEstimator.estimate(
                    centerX = selection.centerX,
                    leftX = rect.left,
                    rightX = rect.right,
                    topY = rect.top,
                    bottomY = rect.bottom,
                    sideCoverage = currentSideCoverage(),
                    verticalPerspective = currentCurve(),
                )
                debugText.text =
                    "模式 柱面  centerX ${selection.centerX.roundToInt()}  radius ${estimate.radius.roundToInt()}\n" +
                        "top ${rect.top.roundToInt()}  bottom ${rect.bottom.roundToInt()}  输出 ${estimate.outputWidth}x${estimate.outputHeight}\n" +
                        "θ[${"%.2f".format(estimate.thetaStart)}, ${"%.2f".format(estimate.thetaEnd)}]  纵向曲率 ${"%.2f".format(estimate.verticalPerspective)}"
            } else {
                val outputWidth = rect.width().roundToInt().coerceIn(240, 2400)
                val outputHeight = rect.height().roundToInt().coerceIn(240, 1600)
                debugText.text =
                    "模式 透视拉正（不做柱面展开）\n" +
                        "top ${rect.top.roundToInt()}  bottom ${rect.bottom.roundToInt()}  输出 ${outputWidth}x$outputHeight"
            }
        }
        editor.onSelectionChanged = { refreshDebug(it) }
        modeGroup.setOnCheckedChangeListener { _, _ -> refreshDebug() }
        arcSeek.setOnSeekBarChangeListener(simpleSeekListener { refreshDebug() })
        curveSeek.setOnSeekBarChangeListener(simpleSeekListener { refreshDebug() })
        editor.post { refreshDebug() }

        val generateButton = primaryButton("生成展开图") {
            val mode = if (modeGroup.checkedRadioButtonId == cylinderButton.id) SingleMode.CYLINDER else SingleMode.PERSPECTIVE
            val selection = editor.selection
            val sideCoverage = currentSideCoverage()
            val verticalPerspective = currentCurve()
            generateButtonState(controls, false)
            lifecycleScope.launch {
                try {
                    val result = withContext(Dispatchers.Default) {
                        generateSingleResult(bitmap, selection, mode, sideCoverage, verticalPerspective)
                    }
                    showResultScreen(result, editSource = bitmap, fromScan = false)
                } catch (error: Throwable) {
                    generateButtonState(controls, true)
                    toast("生成失败：${error.message ?: "未知错误"}")
                }
            }
        }
        controls.addView(spacer(8))
        controls.addView(generateButton)
        root.addView(controls)
        setContentView(root)
    }

    private fun showResultScreen(result: Bitmap, editSource: Bitmap?, fromScan: Boolean) {
        stopCamera()
        val root = verticalRoot()
        val imageView = ImageView(this).apply {
            setImageBitmap(result)
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_CENTER
            setBackgroundColor(Color.rgb(16, 20, 24))
        }
        root.addView(imageView, LinearLayout.LayoutParams(match(), 0, 1f))

        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(14))
            setBackgroundColor(Color.rgb(27, 34, 41))
        }
        controls.addView(body("结果尺寸：${result.width} x ${result.height}"))

        val firstRow = horizontalBar()
        firstRow.addView(primaryButton("保存到相册") {
            ensureSavePermission {
                lifecycleScope.launch {
                    try {
                        val output = withContext(Dispatchers.IO) {
                            ImageSaver.saveToGallery(this@MainActivity, result)
                        }
                        toast("已保存：${output.fileName}")
                    } catch (error: Throwable) {
                        toast("保存失败：${error.message ?: "未知错误"}")
                    }
                }
            }
        }, weightParams(1f))
        firstRow.addView(primaryButton("分享图片") {
            try {
                ImageSaver.shareBitmap(this, result)
            } catch (error: Throwable) {
                toast("分享失败：${error.message ?: "未知错误"}")
            }
        }, weightParams(1f))
        controls.addView(firstRow)

        val secondRow = horizontalBar()
        if (editSource != null) {
            secondRow.addView(secondaryButton("返回编辑") { showEditScreen(editSource) }, weightParams(1f))
        }
        secondRow.addView(secondaryButton(if (fromScan) "继续扫描" else "重新拍摄") {
            if (fromScan) showMultiScanScreen() else showCaptureScreen()
        }, weightParams(1f))
        secondRow.addView(secondaryButton("首页") { showHome() }, weightParams(1f))
        controls.addView(secondRow)

        root.addView(controls)
        setContentView(root)
    }

    private fun showMultiScanScreen() {
        ensureCameraPermission {
            stopCamera()
            val root = verticalRoot()
            val previewFrame = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
            val previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FILL_CENTER }
            previewFrame.addView(previewView, matchFrame())
            previewFrame.addView(GuideOverlayView(this), matchFrame())
            root.addView(previewFrame, LinearLayout.LayoutParams(match(), 0, 1f))

            val controls = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(dp(14), dp(12), dp(14), dp(14))
                setBackgroundColor(Color.rgb(27, 34, 41))
            }
            val qualityText = body("请固定手机，缓慢旋转瓶身。每次旋转一小段后采集一帧。")
            controls.addView(qualityText)

            val buttons = horizontalBar()
            val captureButton = primaryButton("采集一帧") { }
            buttons.addView(captureButton, weightParams(1f))
            buttons.addView(secondaryButton("生成全环展开") { }, weightParams(1f))
            buttons.addView(secondaryButton("首页") { showHome() }, weightParams(1f))
            controls.addView(buttons)

            val frameCountText = body("")
            controls.addView(frameCountText)
            val framesContainer = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            val frameScroll = ScrollView(this).apply { addView(framesContainer) }
            controls.addView(frameScroll, LinearLayout.LayoutParams(match(), dp(150)))
            root.addView(controls)

            fun refreshFrames() {
                frameCountText.text = "已采集 ${scanFrames.size} 帧"
                framesContainer.removeAllViews()
                scanFrames.forEachIndexed { index, frame ->
                    val row = horizontalBar()
                    row.addView(
                        body("帧 ${index + 1}  清晰 ${frame.sharpnessScore.roundToInt()}  曝光 ${"%.2f".format(frame.exposureScore)}"),
                        weightParams(1f),
                    )
                    row.addView(secondaryButton("删除") {
                        scanFrames.removeAt(index)
                        refreshFrames()
                    })
                    framesContainer.addView(row)
                }
            }

            setContentView(root)
            val controller = CameraController(this, previewView) { quality ->
                qualityText.text = "清晰度 ${quality.sharpness.roundToInt()}  曝光 ${"%.2f".format(quality.exposure)}\n固定手机，缓慢旋转瓶身。"
            }
            cameraController = controller
            previewView.setOnTouchListener { _, event ->
                if (event.action == MotionEvent.ACTION_UP) controller.focusAt(event.x, event.y)
                true
            }
            captureButton.setOnClickListener {
                captureButton.isEnabled = false
                captureButton.text = "采集中..."
                controller.takePicture(
                    onResult = { bitmap ->
                        lifecycleScope.launch {
                            val quality = withContext(Dispatchers.Default) {
                                FrameQuality(
                                    sharpness = ImageQualityAnalyzer.calculateSharpness(bitmap),
                                    exposure = ImageQualityAnalyzer.calculateExposureScore(bitmap),
                                )
                            }
                            scanFrames.add(
                                ScanFrame(
                                    bitmap = bitmap,
                                    sharpnessScore = quality.sharpness,
                                    exposureScore = quality.exposure,
                                ),
                            )
                            captureButton.isEnabled = true
                            captureButton.text = "采集一帧"
                            refreshFrames()
                        }
                    },
                    onError = { error ->
                        captureButton.isEnabled = true
                        captureButton.text = "采集一帧"
                        toast("采集失败：${error.message ?: "未知错误"}")
                    },
                )
            }
            (buttons.getChildAt(1) as Button).setOnClickListener {
                if (scanFrames.isEmpty()) {
                    toast("请先采集至少一帧")
                    return@setOnClickListener
                }
                lifecycleScope.launch {
                    try {
                        val stitched = withContext(Dispatchers.Default) {
                            val strips = scanFrames.map { frame ->
                                val bitmap = frame.bitmap
                                StripExtractor.extractCenterStrip(
                                    source = bitmap,
                                    topY = (bitmap.height * 0.15f).roundToInt(),
                                    bottomY = (bitmap.height * 0.85f).roundToInt(),
                                    widthRatio = 0.15f,
                                )
                            }
                            StripStitcher.stitch(strips, overlapRatio = 0.2f)
                        }
                        showResultScreen(stitched, editSource = null, fromScan = true)
                    } catch (error: Throwable) {
                        toast("拼接失败：${error.message ?: "未知错误"}")
                    }
                }
            }
            refreshFrames()
            controller.start { error -> toast("相机启动失败：${error.message ?: "未知错误"}") }
        }
    }

    private fun generateSingleResult(
        bitmap: Bitmap,
        selection: EditSelection,
        mode: SingleMode,
        sideCoverage: Float,
        verticalPerspective: Float,
    ): Bitmap {
        val prepared = bitmap.prepareForProcessing()
        val scale = prepared.second
        val source = prepared.first
        val rect = RectF(selection.rect).apply {
            left *= scale
            right *= scale
            top *= scale
            bottom *= scale
        }
        val centerX = selection.centerX * scale
        val outputHeight = rect.height().roundToInt().coerceIn(240, 1600)

        return when (mode) {
            SingleMode.PERSPECTIVE -> {
                val outputWidth = rect.width().roundToInt().coerceIn(240, 2400)
                PerspectiveCorrector.correct(
                    source = source,
                    points = listOf(
                        PointF(rect.left, rect.top),
                        PointF(rect.right, rect.top),
                        PointF(rect.right, rect.bottom),
                        PointF(rect.left, rect.bottom),
                    ),
                    outputWidth = outputWidth,
                    outputHeight = outputHeight,
                )
            }
            SingleMode.CYLINDER -> {
                val estimate = CylinderProjectionEstimator.estimate(
                    centerX = centerX,
                    leftX = rect.left,
                    rightX = rect.right,
                    topY = rect.top,
                    bottomY = rect.bottom,
                    sideCoverage = sideCoverage,
                    verticalPerspective = verticalPerspective,
                )
                CylinderUnwrapper.unwrap(
                    source = source,
                    params = CylinderParams(
                        centerX = centerX,
                        radius = estimate.radius,
                        topY = rect.top,
                        bottomY = rect.bottom,
                        thetaStart = estimate.thetaStart,
                        thetaEnd = estimate.thetaEnd,
                        outputWidth = estimate.outputWidth,
                        outputHeight = estimate.outputHeight,
                        verticalPerspective = estimate.verticalPerspective,
                    ),
                )
            }
        }
    }

    private fun Bitmap.prepareForProcessing(): Pair<Bitmap, Float> {
        val maxSide = maxOf(width, height)
        if (maxSide <= 2400) return this to 1f
        val scale = 2400f / maxSide
        val scaled = Bitmap.createScaledBitmap(this, (width * scale).roundToInt(), (height * scale).roundToInt(), true)
        return scaled to scale
    }

    private fun ensureCameraPermission(action: () -> Unit) {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            action()
        } else {
            pendingCameraAction = action
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun ensureSavePermission(action: () -> Unit) {
        if (Build.VERSION.SDK_INT > Build.VERSION_CODES.P) {
            action()
            return
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED) {
            action()
        } else {
            pendingSaveAction = action
            requestSavePermission.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE)
        }
    }

    private fun stopCamera() {
        cameraController?.shutdown()
        cameraController = null
    }

    private fun generateButtonState(container: ViewGroup, enabled: Boolean) {
        for (index in 0 until container.childCount) {
            container.getChildAt(index).isEnabled = enabled
        }
    }

    private fun verticalRoot(): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.rgb(16, 20, 24))
            layoutParams = LinearLayout.LayoutParams(match(), match())
        }

    private fun horizontalBar(): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(0, dp(4), 0, dp(4))
        }

    private fun title(text: String): TextView =
        TextView(this).apply {
            this.text = text
            textSize = 28f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            setPadding(0, dp(8), 0, dp(8))
        }

    private fun body(text: String): TextView =
        TextView(this).apply {
            this.text = text
            textSize = 14f
            setTextColor(Color.rgb(230, 235, 240))
            setLineSpacing(4f, 1f)
            setPadding(dp(4), dp(4), dp(4), dp(4))
        }

    private fun overlayText(text: String): TextView =
        body(text).apply {
            gravity = Gravity.CENTER
            setBackgroundColor(Color.argb(150, 0, 0, 0))
            setPadding(dp(12), dp(8), dp(12), dp(8))
        }

    private fun primaryButton(text: String, onClick: () -> Unit): Button =
        Button(this).apply {
            this.text = text
            textSize = 16f
            setOnClickListener { onClick() }
        }

    private fun secondaryButton(text: String, onClick: () -> Unit): Button =
        Button(this).apply {
            this.text = text
            textSize = 14f
            setOnClickListener { onClick() }
        }

    private fun overlayButton(text: String, onClick: () -> Unit): Button =
        secondaryButton(text, onClick).apply {
            setBackgroundColor(Color.argb(190, 20, 24, 28))
            setTextColor(Color.WHITE)
        }

    private fun simpleSeekListener(onChanged: () -> Unit): SeekBar.OnSeekBarChangeListener =
        object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                onChanged()
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit

            override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
        }

    private fun spacer(heightDp: Int): View =
        View(this).apply {
            layoutParams = LinearLayout.LayoutParams(match(), dp(heightDp))
        }

    private fun matchFrame(): FrameLayout.LayoutParams =
        FrameLayout.LayoutParams(match(), match())

    private fun weightParams(weight: Float): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(0, wrap(), weight).apply {
            leftMargin = dp(3)
            rightMargin = dp(3)
        }

    private fun toast(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()
    private fun match(): Int = ViewGroup.LayoutParams.MATCH_PARENT
    private fun wrap(): Int = ViewGroup.LayoutParams.WRAP_CONTENT

    private enum class SingleMode {
        CYLINDER,
        PERSPECTIVE,
    }
}
