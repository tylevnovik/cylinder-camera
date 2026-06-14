package com.cylinder.camera.vision.core

import kotlin.math.cos
import kotlin.math.sin

object CylinderUnwrapCore {
    fun unwrap(
        source: PixelImage,
        centerX: Float,
        radius: Float,
        topY: Float,
        bottomY: Float,
        thetaStart: Float,
        thetaEnd: Float,
        outputWidth: Int,
        outputHeight: Int,
        verticalPerspective: Float = 0f,
    ): PixelImage {
        require(radius > 0f) { "radius must be positive" }
        require(outputWidth > 0) { "outputWidth must be positive" }
        require(outputHeight > 0) { "outputHeight must be positive" }

        val output = PixelImage.empty(outputWidth, outputHeight)
        val midY = (topY + bottomY) / 2f
        val height = bottomY - topY
        val curveStrength = verticalPerspective.coerceIn(0f, 0.6f)
        for (y in 0 until outputHeight) {
            val v = if (outputHeight == 1) 0f else y.toFloat() / (outputHeight - 1)
            for (x in 0 until outputWidth) {
                val u = if (outputWidth == 1) 0f else x.toFloat() / (outputWidth - 1)
                val theta = thetaStart + u * (thetaEnd - thetaStart)
                val sourceX = centerX + radius * sin(theta)
                val yScale = 1f - curveStrength * (1f - cos(theta).coerceAtLeast(0f))
                val sourceY = midY + (v - 0.5f) * height * yScale
                output[x, y] = source.bilinearSample(sourceX, sourceY)
            }
        }
        return output
    }
}
