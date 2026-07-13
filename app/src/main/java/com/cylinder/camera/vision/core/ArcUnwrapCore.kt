package com.cylinder.camera.vision.core

import kotlin.math.sin

/**
 * Cylindrical arc unwrap driven by four independent corner points.
 *
 * For every output pixel (x, y) this back-maps to a source pixel by:
 *
 *  - Horizontal (arc): theta = thetaStart + u * (thetaEnd - thetaStart),
 *    sourceX = centerX + radius * sin(theta). Because the corner span maps
 *    symmetrically to +/-thetaSpan/2 at the same radius, the left and right
 *    halves of the output are mirror images by construction -- the
 *    left/right asymmetry that plagued the axis-aligned model cannot occur.
 *
 *  - Vertical (perspective): the top and bottom edges of the visible arc are
 *    linearly interpolated between TL->TR and BL->BR at column u, so each
 *    column gets its own y range. Left columns use the TL/BL y values, right
 *    columns use the TR/BR y values, and everything in between blends. This
 *    is what makes the four corners independently meaningful.
 *
 * The output preserves true arc length horizontally (uniform sampling on the
 * cylinder surface), so text painted on the cylinder comes out evenly spaced.
 */
object ArcUnwrapCore {
    fun unwrap(
        source: PixelImage,
        centerX: Float,
        radius: Float,
        thetaStart: Float,
        thetaEnd: Float,
        corners: QuadCorners,
        outputWidth: Int,
        outputHeight: Int,
    ): PixelImage {
        require(radius > 0f) { "radius must be positive" }
        require(outputWidth > 0) { "outputWidth must be positive" }
        require(outputHeight > 0) { "outputHeight must be positive" }
        require(thetaEnd > thetaStart) { "thetaEnd must be greater than thetaStart" }

        val output = PixelImage.empty(outputWidth, outputHeight)
        val thetaSpan = thetaEnd - thetaStart

        for (y in 0 until outputHeight) {
            val v = if (outputHeight == 1) 0f else y.toFloat() / (outputHeight - 1)
            for (x in 0 until outputWidth) {
                val u = if (outputWidth == 1) 0f else x.toFloat() / (outputWidth - 1)

                val theta = thetaStart + u * thetaSpan
                val sourceX = centerX + radius * sin(theta)

                // Column-dependent vertical range, interpolated across corners.
                val vertical = corners.verticalBounds(u)
                val sourceY = vertical.yTop + (vertical.yBottom - vertical.yTop) * v

                output[x, y] = source.bilinearSample(sourceX, sourceY)
            }
        }
        return output
    }
}
