package com.cylinder.camera.vision.core

import kotlin.math.roundToInt

/**
 * Extracts a narrow, true-arc-length strip from one frame by reusing
 * [ArcUnwrapCore] with a small symmetric theta window.
 *
 * Unlike [StripCore.extractCenterStrip] (which returns raw pixels and therefore
 * distorts horizontal scale on a curved surface), this produces a front-facing,
 * uniformly-sampled-in-arc-length slice. This is the per-frame primitive that
 * makes single-image unwrap and multi-frame panorama synthesis share the same
 * kernel: a panorama is just N narrow-window strips stitched along the arc axis.
 *
 * Output width = radius * (2 * thetaHalfWindow), i.e. true arc length, so
 * horizontal pixel density is identical across strips regardless of frame.
 */
object ArcStripCore {
    fun extract(
        source: PixelImage,
        centerX: Float,
        radius: Float,
        topY: Float,
        bottomY: Float,
        thetaHalfWindow: Float,
    ): PixelImage {
        require(thetaHalfWindow > 0f) { "thetaHalfWindow must be positive" }
        val span = thetaHalfWindow * 2f
        val outputWidth = (radius * span).roundToInt().coerceAtLeast(1)
        val outputHeight = (bottomY - topY).roundToInt().coerceAtLeast(1)

        // Corners collapse horizontally (x=centerX for all four) because the
        // arc sampler derives x from centerX + radius*sin(theta); corners only
        // drive the vertical y interpolation, which we want uniform here.
        val corners = QuadCorners(
            tl = Pt(centerX, topY),
            tr = Pt(centerX, topY),
            bl = Pt(centerX, bottomY),
            br = Pt(centerX, bottomY),
        )
        return ArcUnwrapCore.unwrap(
            source = source,
            centerX = centerX,
            radius = radius,
            thetaStart = -thetaHalfWindow,
            thetaEnd = thetaHalfWindow,
            corners = corners,
            outputWidth = outputWidth,
            outputHeight = outputHeight,
        )
    }

    /** Convenience overload taking shared [CylinderGeometry]. */
    fun extract(source: PixelImage, geometry: CylinderGeometry, thetaHalfWindow: Float): PixelImage =
        extract(
            source = source,
            centerX = geometry.centerX,
            radius = geometry.radius,
            topY = geometry.topY,
            bottomY = geometry.bottomY,
            thetaHalfWindow = thetaHalfWindow,
        )
}
