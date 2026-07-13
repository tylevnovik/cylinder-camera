package com.cylinder.camera.vision

import android.graphics.Bitmap
import com.cylinder.camera.vision.core.CylinderGeometry
import com.cylinder.camera.vision.core.PanoramaBuilder

/**
 * Bitmap-facing result of [PanoramaBuilderFacade.build]. Mirrors
 * [com.cylinder.camera.vision.core.PanoramaResult] but holds a [Bitmap] for
 * direct UI consumption.
 */
data class BitmapPanoramaResult(
    val panorama: Bitmap,
    val offsetsX: List<Int>,
    val offsetsY: List<Float>,
    val confidences: List<Float>,
    val accumulatedAngle: Float,
    val isClosed: Boolean,
)

/**
 * Android facade for [PanoramaBuilder]. Converts each [Bitmap] frame to a
 * [com.cylinder.camera.vision.core.PixelImage], runs the pure-Kotlin pipeline,
 * and returns a [BitmapPanoramaResult] whose panorama is a [Bitmap].
 */
object PanoramaBuilderFacade {
    fun build(
        frames: List<Bitmap>,
        geometry: CylinderGeometry,
        thetaHalfWindow: Float,
        searchRange: Int,
    ): BitmapPanoramaResult {
        val pixelFrames = frames.map { it.toPixelImage() }
        val result = PanoramaBuilder.build(pixelFrames, geometry, thetaHalfWindow, searchRange)
        return BitmapPanoramaResult(
            panorama = result.panorama.toBitmap(),
            offsetsX = result.offsetsX,
            offsetsY = result.offsetsY,
            confidences = result.confidences,
            accumulatedAngle = result.accumulatedAngle,
            isClosed = result.isClosed,
        )
    }
}
