package com.cylinder.camera.vision.core

import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class CylinderProjectionEstimate(
    val radius: Float,
    val thetaStart: Float,
    val thetaEnd: Float,
    val outputWidth: Int,
    val outputHeight: Int,
    val verticalPerspective: Float,
)

object CylinderProjectionEstimator {
    fun estimate(
        centerX: Float,
        leftX: Float,
        rightX: Float,
        topY: Float,
        bottomY: Float,
        sideCoverage: Float = 0.96f,
        minOutputWidth: Int = 480,
        maxOutputWidth: Int = 2400,
        minOutputHeight: Int = 240,
        maxOutputHeight: Int = 1800,
        verticalPerspective: Float = 0.18f,
    ): CylinderProjectionEstimate {
        require(rightX > leftX) { "rightX must be greater than leftX" }
        require(bottomY > topY) { "bottomY must be greater than topY" }

        val coverage = sideCoverage.coerceIn(0.5f, 1f)
        val leftDistance = leftX - centerX
        val rightDistance = rightX - centerX
        val maxDistance = max(abs(leftDistance), abs(rightDistance)).coerceAtLeast(1f)
        val radius = maxDistance / coverage

        val rawStart = asin((leftDistance / radius).coerceIn(-coverage, coverage))
        val rawEnd = asin((rightDistance / radius).coerceIn(-coverage, coverage))
        val thetaStart = min(rawStart, rawEnd)
        val thetaEnd = max(rawStart, rawEnd)
        val arcWidth = (radius * (thetaEnd - thetaStart))
            .roundToInt()
            .coerceIn(minOutputWidth, maxOutputWidth)
        val outputHeight = (bottomY - topY)
            .roundToInt()
            .coerceIn(minOutputHeight, maxOutputHeight)

        return CylinderProjectionEstimate(
            radius = radius,
            thetaStart = thetaStart,
            thetaEnd = thetaEnd,
            outputWidth = arcWidth,
            outputHeight = outputHeight,
            verticalPerspective = verticalPerspective.coerceIn(0f, 0.6f),
        )
    }
}
