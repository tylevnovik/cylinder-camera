package com.cylinder.camera.camera

import android.hardware.camera2.CaptureRequest
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.view.Surface
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.TorchState
import androidx.annotation.OptIn as AndroidxOptIn
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.io.ByteArrayOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.abs

data class FrameQuality(
    val sharpness: Float,
    val exposure: Float,
)

class CameraController(
    private val lifecycleOwner: LifecycleOwner,
    private val previewView: PreviewView,
    private val onQuality: (FrameQuality) -> Unit = {},
) {
    private val context = previewView.context
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private var cameraProvider: ProcessCameraProvider? = null
    private var imageCapture: ImageCapture? = null
    private var camera: Camera? = null
    private var lastAnalysisAt = 0L
    private var aeAwbLocked = false

    fun start(onError: (Throwable) -> Unit = {}) {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener(
            {
                try {
                    cameraProvider = providerFuture.get()
                    bindUseCases()
                } catch (error: Throwable) {
                    onError(error)
                }
            },
            ContextCompat.getMainExecutor(context),
        )
    }

    fun stop() {
        cameraProvider?.unbindAll()
    }

    fun shutdown() {
        stop()
        cameraExecutor.shutdown()
    }

    fun toggleTorch(): Boolean {
        val camera = camera ?: return false
        val enable = camera.cameraInfo.torchState.value != TorchState.ON
        camera.cameraControl.enableTorch(enable)
        return enable
    }

    @AndroidxOptIn(ExperimentalCamera2Interop::class)
    fun toggleExposureAndWhiteBalanceLock(): Boolean {
        val activeCamera = camera ?: return false
        val enable = !aeAwbLocked
        val options = CaptureRequestOptions.Builder()
            .setCaptureRequestOption(CaptureRequest.CONTROL_AE_LOCK, enable)
            .setCaptureRequestOption(CaptureRequest.CONTROL_AWB_LOCK, enable)
            .build()
        Camera2CameraControl.from(activeCamera.cameraControl).setCaptureRequestOptions(options)
        aeAwbLocked = enable
        return enable
    }

    fun focusAt(viewX: Float, viewY: Float) {
        val activeCamera = camera ?: return
        val point = previewView.meteringPointFactory.createPoint(viewX, viewY)
        val action = FocusMeteringAction.Builder(
            point,
            FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE,
        )
            .setAutoCancelDuration(3, TimeUnit.SECONDS)
            .build()
        activeCamera.cameraControl.startFocusAndMetering(action)
    }

    fun takePicture(
        onResult: (Bitmap) -> Unit,
        onError: (Throwable) -> Unit,
    ) {
        val capture = imageCapture ?: run {
            onError(IllegalStateException("Camera is not ready"))
            return
        }
        capture.targetRotation = previewView.display?.rotation ?: Surface.ROTATION_0
        capture.takePicture(
            cameraExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    try {
                        val bitmap = image.toBitmapWithRotation()
                        ContextCompat.getMainExecutor(context).execute { onResult(bitmap) }
                    } catch (error: Throwable) {
                        ContextCompat.getMainExecutor(context).execute { onError(error) }
                    } finally {
                        image.close()
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    ContextCompat.getMainExecutor(context).execute { onError(exception) }
                }
            },
        )
    }

    private fun bindUseCases() {
        val provider = cameraProvider ?: return
        provider.unbindAll()

        val preview = Preview.Builder().build().also {
            it.setSurfaceProvider(previewView.surfaceProvider)
        }
        val capture = ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .setTargetRotation(previewView.display?.rotation ?: Surface.ROTATION_0)
            .build()
        val analysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()
            .also { analyzer ->
                analyzer.setAnalyzer(cameraExecutor) { image ->
                    analyzeFrame(image)
                    image.close()
                }
            }

        imageCapture = capture
        aeAwbLocked = false
        camera = provider.bindToLifecycle(
            lifecycleOwner,
            CameraSelector.DEFAULT_BACK_CAMERA,
            preview,
            capture,
            analysis,
        )
    }

    private fun analyzeFrame(image: ImageProxy) {
        val now = System.currentTimeMillis()
        if (now - lastAnalysisAt < 1_000L) return
        lastAnalysisAt = now
        val quality = image.calculateQuality()
        ContextCompat.getMainExecutor(context).execute { onQuality(quality) }
    }

    private fun ImageProxy.toBitmapWithRotation(): Bitmap {
        val encoded = if (format == ImageFormat.JPEG) jpegBytes() else yuv420ToJpegBytes()
        val decoded = BitmapFactory.decodeByteArray(encoded, 0, encoded.size)
            ?: error("Unable to decode captured image")
        val rotation = imageInfo.rotationDegrees
        if (rotation == 0) return decoded
        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        return Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true)
    }

    private fun ImageProxy.jpegBytes(): ByteArray {
        val buffer = planes[0].buffer.duplicate()
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        return bytes
    }

    private fun ImageProxy.yuv420ToJpegBytes(): ByteArray {
        val nv21 = yuv420ToNv21()
        val yuvImage = YuvImage(nv21, ImageFormat.NV21, width, height, null)
        return ByteArrayOutputStream().use { output ->
            yuvImage.compressToJpeg(Rect(0, 0, width, height), 94, output)
            output.toByteArray()
        }
    }

    private fun ImageProxy.yuv420ToNv21(): ByteArray {
        val output = ByteArray(width * height * 3 / 2)
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val yBuffer = yPlane.buffer.duplicate()
        val uBuffer = uPlane.buffer.duplicate()
        val vBuffer = vPlane.buffer.duplicate()

        var outputIndex = 0
        for (row in 0 until height) {
            val rowStart = row * yPlane.rowStride
            for (col in 0 until width) {
                output[outputIndex++] = yBuffer.get(rowStart + col * yPlane.pixelStride)
            }
        }

        val chromaHeight = height / 2
        val chromaWidth = width / 2
        for (row in 0 until chromaHeight) {
            for (col in 0 until chromaWidth) {
                val vIndex = row * vPlane.rowStride + col * vPlane.pixelStride
                val uIndex = row * uPlane.rowStride + col * uPlane.pixelStride
                output[outputIndex++] = vBuffer.get(vIndex)
                output[outputIndex++] = uBuffer.get(uIndex)
            }
        }

        return output
    }

    private fun ImageProxy.calculateQuality(): FrameQuality {
        val plane = planes.firstOrNull() ?: return FrameQuality(0f, 0f)
        val buffer = plane.buffer.duplicate()
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val step = 4
        var luminanceSum = 0L
        var clipped = 0
        var count = 0
        var sharpnessSum = 0.0
        var sharpnessCount = 0

        fun luma(x: Int, y: Int): Int =
            buffer.get(y * rowStride + x * pixelStride).toInt() and 0xFF

        var y = 0
        while (y < height) {
            var x = 0
            while (x < width) {
                val value = luma(x, y)
                luminanceSum += value
                if (value <= 8 || value >= 247) clipped++
                count++

                if (x + step < width && y + step < height) {
                    val dx = abs(luma(x + step, y) - value)
                    val dy = abs(luma(x, y + step) - value)
                    sharpnessSum += (dx * dx + dy * dy).toDouble()
                    sharpnessCount++
                }
                x += step
            }
            y += step
        }

        if (count == 0) return FrameQuality(0f, 0f)
        val mean = luminanceSum.toFloat() / count
        val exposure = (1f - abs(mean - 128f) / 128f - clipped.toFloat() / count * 0.5f).coerceIn(0f, 1f)
        val sharpness = if (sharpnessCount == 0) 0f else (sharpnessSum / sharpnessCount).toFloat()
        return FrameQuality(sharpness = sharpness, exposure = exposure)
    }
}
