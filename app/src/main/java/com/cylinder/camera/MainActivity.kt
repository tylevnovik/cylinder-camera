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
import com.cylinder.camera.ui.ScanProgressRing
import com.cylinder.camera.ui.scaled
import com.cylinder.camera.ui.toQuad
import com.cylinder.camera.vision.ArcStripExtractor
import com.cylinder.camera.vision.ArcUnwrapper
import com.cylinder.camera.vision.ImageQualityAnalyzer
import com.cylinder.camera.vision.PanoramaBuilderFacade
import com.cylinder.camera.vision.PerspectiveCorrector
import com.cylinder.camera.vision.StripAligner
import com.cylinder.camera.vision.UnwrapParams
import com.cylinder.camera.vision.detection.LabelDetector
import com.cylinder.camera.vision.toPixelImage
import com.cylinder.camera.vision.core.ArcEstimator
import com.cylinder.camera.vision.core.CylinderEdgeDetector
import com.cylinder.camera.vision.core.CylinderGeometry
import com.cylinder.camera.vision.core.Pt
import com.cylinder.camera.vision.core.QuadCorners
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {
    private var cameraController: CameraController? = null
    private var pendingCameraAction: (() -> Unit)? = null
    private var pendingSaveAction: (() -> Unit)? = null
    private var capturedBitmap: Bitmap? = null
    private val scanFrames = mutableListOf<ScanFrame>()
    private var accumulatedScanAngle = 0f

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
        root.setPadding(dp(24), dp(40), dp(24), dp(24))

        // Hero: logo + app name + tagline
        val hero = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(0, dp(8), 0, dp(20))
        }
        hero.addView(
            ImageView(this).apply {
                setImageResource(R.drawable.ic_logo_mark)
                layoutParams = LinearLayout.LayoutParams(dp(72), dp(72))
            },
        )
        hero.addView(spacer(8))
        hero.addView(
            TextView(this).apply {
                text = getString(R.string.app_name)
                textSize = 26f
                setTextColor(getColor(R.color.color_text))
                gravity = Gravity.CENTER
            },
        )
        hero.addView(
            TextView(this).apply {
                text = getString(R.string.app_tagline)
                textSize = 14f
                setTextColor(getColor(R.color.color_text_secondary))
                gravity = Gravity.CENTER
            },
        )
        root.addView(hero)

        // Feature cards
        root.addView(
            featureCard(
                iconRes = R.drawable.ic_feature_single,
                titleRes = R.string.feature_single_title,
                descRes = R.string.feature_single_desc,
                onClick = { showCaptureScreen() },
            ),
        )
        root.addView(spacer(12))
        root.addView(
            featureCard(
                iconRes = R.drawable.ic_feature_scan,
                titleRes = R.string.feature_scan_title,
                descRes = R.string.feature_scan_desc,
                onClick = { showMultiScanScreen() },
            ),
        )
        root.addView(spacer(12))
        root.addView(
            featureCard(
                iconRes = R.drawable.ic_feature_import,
                titleRes = R.string.feature_import_title,
                descRes = R.string.feature_import_desc,
                onClick = { importImageLauncher.launch("image/*") },
            ),
        )
        root.addView(spacer(24))

        root.addView(
            TextView(this).apply {
                text = "MVP · CameraX + OpenCV 4.12 · 纯 Kotlin 实现"
                textSize = 11f
                setTextColor(getColor(R.color.color_text_tertiary))
                gravity = Gravity.CENTER
            },
        )

        setContentView(root)
    }

    private fun featureCard(
        iconRes: Int,
        titleRes: Int,
        descRes: Int,
        onClick: () -> Unit,
    ): View = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setBackgroundResource(R.drawable.bg_card)
        setPadding(dp(18), dp(18), dp(18), dp(18))
        isClickable = true
        isFocusable = true
        setOnClickListener { onClick() }
        addView(
            ImageView(this@MainActivity).apply {
                setImageResource(iconRes)
                layoutParams = LinearLayout.LayoutParams(dp(40), dp(40))
            },
        )
        val textColumn = LinearLayout(this@MainActivity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), 0, 0, 0)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        textColumn.addView(
            TextView(this@MainActivity).apply {
                text = getString(titleRes)
                textSize = 17f
                setTextColor(getColor(R.color.color_text))
            },
        )
        textColumn.addView(
            TextView(this@MainActivity).apply {
                text = getString(descRes)
                textSize = 13f
                setTextColor(getColor(R.color.color_text_secondary))
                setLineSpacing(2f, 1f)
            },
        )
        addView(textColumn)
        addView(
            TextView(this@MainActivity).apply {
                text = "›"
                textSize = 28f
                setTextColor(getColor(R.color.color_text_tertiary))
            },
        )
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
            val captureSpinner = ProgressBar(this).apply {
                visibility = View.GONE
                indeterminateTintList = android.content.res.ColorStateList.valueOf(getColor(R.color.color_primary))
            }
            root.addView(
                captureSpinner,
                FrameLayout.LayoutParams(dp(40), dp(40), Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply {
                    bottomMargin = dp(36)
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
                captureButton.visibility = View.INVISIBLE
                captureSpinner.visibility = View.VISIBLE
                controller.takePicture(
                    onResult = { bitmap ->
                        capturedBitmap = bitmap
                        showEditScreen(bitmap)
                    },
                    onError = { error ->
                        captureButton.isEnabled = true
                        captureButton.visibility = View.VISIBLE
                        captureSpinner.visibility = View.GONE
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
        val arcSeek = SeekBar(this).apply {
            max = 100
            progress = 80
        }
        controls.addView(arcLabel)
        controls.addView(arcSeek)
        // thetaSpan is the visible arc half-angle the unwrap inverts. Larger
        // span = more aggressive de-curving of the cylinder edges. Mapped to
        // ~120°..180° (the practical range for a phone photo of a cylinder).
        fun currentThetaSpan(): Float = (120f + arcSeek.progress / 100f * 60f) * (PI / 180f).toFloat()
        fun refreshDebug(selection: EditSelection = editor.currentSelection) {
            val mode = if (modeGroup.checkedRadioButtonId == cylinderButton.id) "柱面" else "透视"
            val spanDeg = currentThetaSpan() * 180f / PI.toFloat()
            arcLabel.text = "弧覆盖角度：${spanDeg.roundToInt()}°（越大，侧边展开越强）"
            val cylinderControlsVisible = mode == "柱面"
            arcLabel.visibility = if (cylinderControlsVisible) View.VISIBLE else View.GONE
            arcSeek.visibility = if (cylinderControlsVisible) View.VISIBLE else View.GONE
            if (mode == "柱面") {
                val corners = selection.toQuad()
                val estimate = ArcEstimator.estimate(corners, thetaSpan = currentThetaSpan())
                debugText.text =
                    "模式 柱面  centerX ${estimate.centerX.roundToInt()}  radius ${estimate.radius.roundToInt()}\n" +
                        "TL(${selection.tl.x.roundToInt()},${selection.tl.y.roundToInt()}) " +
                        "TR(${selection.tr.x.roundToInt()},${selection.tr.y.roundToInt()})\n" +
                        "BL(${selection.bl.x.roundToInt()},${selection.bl.y.roundToInt()}) " +
                        "BR(${selection.br.x.roundToInt()},${selection.br.y.roundToInt()})\n" +
                        "弧角 ${spanDeg.roundToInt()}°  输出 ${estimate.outputWidth}x${estimate.outputHeight}"
            } else {
                debugText.text =
                    "模式 透视拉正（四点拉直，不做柱面展开）\n" +
                        "四角点 ${selection.tl.x.roundToInt()},${selection.tl.y.roundToInt()} → " +
                        "${selection.br.x.roundToInt()},${selection.br.y.roundToInt()}"
            }
        }
        editor.onSelectionChanged = { refreshDebug(it) }
        modeGroup.setOnCheckedChangeListener { _, _ -> refreshDebug() }
        arcSeek.setOnSeekBarChangeListener(simpleSeekListener { refreshDebug() })
        editor.post { refreshDebug() }

        // Auto-detect the label corners on a background thread; fall back to the
        // default rectangle silently when detection fails.
        lifecycleScope.launch {
            val detected = withContext(Dispatchers.Default) {
                runCatching { LabelDetector.detect(bitmap) }.getOrNull()
            }
            if (detected != null && detected.size == 4) {
                editor.setSelection(
                    EditSelection(
                        tl = detected[0],
                        tr = detected[1],
                        bl = detected[3],
                        br = detected[2],
                    ),
                )
            }
        }

        val generateButton = primaryButton("生成展开图") {
            val mode = if (modeGroup.checkedRadioButtonId == cylinderButton.id) SingleMode.CYLINDER else SingleMode.PERSPECTIVE
            val selection = editor.currentSelection
            val thetaSpan = currentThetaSpan()
            generateButtonState(controls, false)
            lifecycleScope.launch {
                try {
                    val result = withContext(Dispatchers.Default) {
                        generateSingleResult(bitmap, selection, mode, thetaSpan)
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

        // Top bar
        val topBar = horizontalBar().apply { setPadding(dp(14), dp(10), dp(14), dp(6)) }
        topBar.addView(
            TextView(this).apply {
                text = "展开结果"
                textSize = 18f
                setTextColor(getColor(R.color.color_text))
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    gravity = Gravity.CENTER_VERTICAL
                }
            },
        )
        topBar.addView(
            secondaryButton("首页") { showHome() },
        )
        root.addView(topBar)

        // Image area: mode container (compare / source / result)
        val container = FrameLayout(this).apply {
            setBackgroundColor(Color.rgb(11, 14, 18))
        }
        root.addView(container, LinearLayout.LayoutParams(match(), 0, 1f))

        // Always-available single result view
        val resultView = ImageView(this).apply {
            setImageBitmap(result)
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_CENTER
            visibility = View.GONE
        }
        container.addView(resultView, matchFrame())

        // Optional before/after compare view (only when source exists)
        val compareView: View? = if (editSource != null) {
            beforeAfterView(editSource, result).apply { visibility = View.GONE }
                .also { container.addView(it, matchFrame()) }
        } else {
            null
        }

        // Optional source view
        val sourceView: View? = if (editSource != null) {
            ImageView(this).apply {
                setImageBitmap(editSource)
                adjustViewBounds = true
                scaleType = ImageView.ScaleType.FIT_CENTER
                visibility = View.GONE
            }.also { container.addView(it, matchFrame()) }
        } else {
            null
        }

        // Mode chips
        val modeBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(dp(14), dp(8), dp(14), dp(8))
            setBackgroundColor(Color.rgb(11, 14, 18))
        }
        if (editSource != null) {
            val modeGroup = RadioGroup(this).apply {
                orientation = RadioGroup.HORIZONTAL
            }
            val compareBtn = RadioButton(this).apply {
                id = View.generateViewId()
                text = "对比"
                setTextColor(getColor(R.color.color_text))
                isChecked = true
            }
            val sourceBtn = RadioButton(this).apply {
                id = View.generateViewId()
                text = "原图"
                setTextColor(getColor(R.color.color_text_secondary))
            }
            val resultBtn = RadioButton(this).apply {
                id = View.generateViewId()
                text = "展开"
                setTextColor(getColor(R.color.color_text_secondary))
            }
            modeGroup.addView(compareBtn)
            modeGroup.addView(sourceBtn)
            modeGroup.addView(resultBtn)
            modeGroup.setOnCheckedChangeListener { _, checkedId ->
                compareView?.visibility = if (checkedId == compareBtn.id) View.VISIBLE else View.GONE
                sourceView?.visibility = if (checkedId == sourceBtn.id) View.VISIBLE else View.GONE
                resultView.visibility = if (checkedId == resultBtn.id) View.VISIBLE else View.GONE
            }
            modeBar.addView(modeGroup)
            // Default: compare view visible
            compareView?.visibility = View.VISIBLE
        } else {
            resultView.visibility = View.VISIBLE
        }
        root.addView(modeBar)

        // Bottom controls
        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(8), dp(14), dp(14))
            setBackgroundColor(getColor(R.color.color_surface))
        }
        controls.addView(
            TextView(this).apply {
                text = "结果尺寸：${result.width} x ${result.height}"
                textSize = 13f
                setTextColor(getColor(R.color.color_text_secondary))
                setPadding(dp(4), dp(2), dp(4), dp(8))
            },
        )

        val firstRow = horizontalBar()
        firstRow.addView(
            primaryButton("保存到相册") {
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
            },
            weightParams(1f),
        )
        firstRow.addView(
            primaryButton("分享图片") {
                try {
                    ImageSaver.shareBitmap(this, result)
                } catch (error: Throwable) {
                    toast("分享失败：${error.message ?: "未知错误"}")
                }
            },
            weightParams(1f),
        )
        controls.addView(firstRow)

        val secondRow = horizontalBar()
        if (editSource != null) {
            secondRow.addView(secondaryButton("返回编辑") { showEditScreen(editSource) }, weightParams(1f))
        }
        secondRow.addView(
            secondaryButton(if (fromScan) "继续扫描" else "重新拍摄") {
                if (fromScan) showMultiScanScreen() else showCaptureScreen()
            },
            weightParams(1f),
        )
        controls.addView(secondRow)

        root.addView(controls)
        setContentView(root)
    }

    /** Side-by-side before/after comparison view with a labeled divider. */
    private fun beforeAfterView(before: Bitmap, after: Bitmap): View =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(Color.rgb(11, 14, 18))
            addView(
                ImageView(this@MainActivity).apply {
                    setImageBitmap(before)
                    scaleType = ImageView.ScaleType.FIT_CENTER
                    setBackgroundColor(Color.rgb(11, 14, 18))
                    layoutParams = LinearLayout.LayoutParams(0, match(), 1f)
                },
            )
            // Divider with labels
            addView(
                LinearLayout(this@MainActivity).apply {
                    orientation = LinearLayout.VERTICAL
                    setBackgroundColor(getColor(R.color.color_primary))
                    layoutParams = LinearLayout.LayoutParams(dp(2), match())
                    addView(
                        TextView(this@MainActivity).apply {
                            text = "原图"
                            textSize = 10f
                            setTextColor(Color.WHITE)
                            gravity = Gravity.CENTER
                            setPadding(dp(4), dp(8), dp(4), dp(8))
                            setBackgroundColor(getColor(R.color.color_primary))
                        },
                    )
                    addView(
                        View(this@MainActivity).apply {
                            layoutParams = LinearLayout.LayoutParams(match(), 0, 1f)
                        },
                    )
                    addView(
                        TextView(this@MainActivity).apply {
                            text = "展开"
                            textSize = 10f
                            setTextColor(Color.WHITE)
                            gravity = Gravity.CENTER
                            setPadding(dp(4), dp(8), dp(4), dp(8))
                            setBackgroundColor(getColor(R.color.color_primary))
                        },
                    )
                },
            )
            addView(
                ImageView(this@MainActivity).apply {
                    setImageBitmap(after)
                    scaleType = ImageView.ScaleType.FIT_CENTER
                    setBackgroundColor(Color.rgb(11, 14, 18))
                    layoutParams = LinearLayout.LayoutParams(0, match(), 1f)
                },
            )
        }

    private fun showMultiScanScreen() {
        ensureCameraPermission {
            stopCamera()
            accumulatedScanAngle = 0f
            val root = verticalRoot()
            val previewFrame = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
            val previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FILL_CENTER }
            previewFrame.addView(previewView, matchFrame())
            previewFrame.addView(GuideOverlayView(this), matchFrame())
            val progressRing = ScanProgressRing(this).apply {
                angleDeg = 0f
                hint = "采集一帧开始"
            }
            previewFrame.addView(
                progressRing,
                FrameLayout.LayoutParams(dp(144), dp(144), Gravity.BOTTOM or Gravity.END).apply {
                    marginEnd = dp(18)
                    bottomMargin = dp(18)
                },
            )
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
                            // Real-time guidance: align this frame's arc strip
                            // against the previous one to update the covered
                            // angle. offset/radius is the per-step rotation.
                            if (scanFrames.size >= 2) {
                                val prev = scanFrames[scanFrames.size - 2].bitmap
                                val curr = scanFrames.last().bitmap
                                val geometry = scanGeometryFor(curr)
                                val stepDeg = withContext(Dispatchers.Default) {
                                    val prevStrip = ArcStripExtractor.extract(prev, geometry, 0.5f)
                                    val currStrip = ArcStripExtractor.extract(curr, geometry, 0.5f)
                                    val searchRange = currStrip.width
                                    val align = StripAligner.align(prevStrip, currStrip, searchRangeX = searchRange)
                                    Math.toDegrees((align.offsetPx / geometry.radius).toDouble())
                                }.toFloat()
                                accumulatedScanAngle += stepDeg
                                progressRing.angleDeg = accumulatedScanAngle
                                progressRing.hint = "本步 +%.1f°".format(stepDeg)
                                qualityText.text =
                                    "已覆盖 %.0f° / 360°  (本步 %.1f°)\n固定手机，缓慢旋转瓶身。".format(
                                        accumulatedScanAngle, stepDeg,
                                    )
                                if (accumulatedScanAngle >= 342f) {
                                    toast("已接近一圈，可生成全环展开")
                                }
                            } else {
                                progressRing.hint = "已采集 1 帧，继续旋转"
                            }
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
                        val result = withContext(Dispatchers.Default) {
                            val first = scanFrames.first().bitmap
                            val geometry = scanGeometryFor(first)
                            PanoramaBuilderFacade.build(
                                frames = scanFrames.map { it.bitmap },
                                geometry = geometry,
                                thetaHalfWindow = 0.5f,
                                searchRange = (geometry.radius * 1.0f).toInt().coerceAtLeast(1),
                            )
                        }
                        if (result.isClosed) {
                            toast("已检测到闭合，输出 360° 展开图")
                        }
                        showResultScreen(result.panorama, editSource = null, fromScan = true)
                    } catch (error: Throwable) {
                        toast("拼接失败：${error.message ?: "未知错误"}")
                    }
                }
            }
            refreshFrames()
            controller.start { error -> toast("相机启动失败：${error.message ?: "未知错误"}") }
        }
    }

    /**
     * Cylinder geometry for multi-scan. Tries auto-detection via edge analysis
     * first (CylinderEdgeDetector); falls back to a centered default if the
     * detector can't find edges. Correct radius is critical: a wrong radius
     * causes arc strips to sample background pixels, which destroys NCC
     * alignment and makes the accumulated angle wildly wrong.
     */
    private fun scanGeometryFor(bitmap: Bitmap): CylinderGeometry {
        val detected = CylinderEdgeDetector.detect(bitmap.toPixelImage())
        return detected ?: CylinderGeometry(
            centerX = bitmap.width / 2f,
            radius = (bitmap.width * 0.25f).coerceAtLeast(1f),
            topY = bitmap.height * 0.15f,
            bottomY = bitmap.height * 0.85f,
        )
    }

    private fun generateSingleResult(
        bitmap: Bitmap,
        selection: EditSelection,
        mode: SingleMode,
        thetaSpan: Float,
    ): Bitmap {
        val prepared = bitmap.prepareForProcessing()
        val scale = prepared.second
        val source = prepared.first

        // Scale the four corner points into the processing-resolution space.
        val scaledSelection = selection.scaled(scale)
        val corners = scaledSelection.toQuad()

        val avgHeight = (
            (abs(scaledSelection.tr.y - scaledSelection.tl.y)) +
                (abs(scaledSelection.br.y - scaledSelection.bl.y))
            ) / 2f
        val outputHeight = avgHeight.roundToInt().coerceIn(240, 1600)

        return when (mode) {
            SingleMode.PERSPECTIVE -> {
                val avgWidth = (
                    (abs(scaledSelection.tr.x - scaledSelection.tl.x)) +
                        (abs(scaledSelection.br.x - scaledSelection.bl.x))
                    ) / 2f
                val outputWidth = avgWidth.roundToInt().coerceIn(240, 2400)
                PerspectiveCorrector.correct(
                    source = source,
                    points = listOf(
                        PointF(corners.tl.x, corners.tl.y),
                        PointF(corners.tr.x, corners.tr.y),
                        PointF(corners.br.x, corners.br.y),
                        PointF(corners.bl.x, corners.bl.y),
                    ),
                    outputWidth = outputWidth,
                    outputHeight = outputHeight,
                )
            }
            SingleMode.CYLINDER -> {
                ArcUnwrapper.unwrap(
                    source = source,
                    params = UnwrapParams(
                        corners = corners,
                        thetaSpan = thetaSpan,
                        outputWidth = 0,
                        outputHeight = outputHeight,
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
            setBackgroundResource(R.drawable.bg_button_primary)
            setTextColor(getColor(R.color.color_text))
            setOnClickListener { onClick() }
        }

    private fun secondaryButton(text: String, onClick: () -> Unit): Button =
        Button(this).apply {
            this.text = text
            textSize = 14f
            setBackgroundResource(R.drawable.bg_button_secondary)
            setTextColor(getColor(R.color.color_text))
            setOnClickListener { onClick() }
        }

    private fun overlayButton(text: String, onClick: () -> Unit): Button =
        Button(this).apply {
            this.text = text
            textSize = 14f
            setBackgroundResource(R.drawable.bg_button_overlay)
            setTextColor(Color.WHITE)
            setOnClickListener { onClick() }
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
