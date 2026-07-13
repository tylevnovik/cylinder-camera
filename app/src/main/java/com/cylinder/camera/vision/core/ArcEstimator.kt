package com.cylinder.camera.vision.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Result of estimating the cylindrical arc geometry from four corner points.
 *
 * The cylinder is modeled as a circle of [radius] whose axis projects to
 * [centerX] in source-image space. The visible arc spans [thetaStart] to
 * [thetaEnd] (radians). The unwrapped output should be [outputWidth] x
 * [outputHeight] so that horizontal pixel density equals true arc length
 * (radius * angle) on the cylinder surface.
 */
data class ArcEstimate(
    val centerX: Float,
    val radius: Float,
    val thetaStart: Float,
    val thetaEnd: Float,
    val outputWidth: Int,
    val outputHeight: Int,
)

/**
 * Estimates cylindrical arc geometry from four independent corner points.
 *
 * Unlike the previous axis-aligned model (which took a rectangle + centerX and
 * derived radius from the larger of the two horizontal distances, causing
 * asymmetric distortion), this estimator derives the circle symmetrically from
 * the corner span: both the left and right edges map to theta = +/-thetaSpan/2
 * at the same radius, so the two sides are mirror images of each other by
 * construction.
 *
 * The visible arc half-angle [thetaSpan] is an input: it expresses how large a
 * fraction of the cylinder circumference the selection covers. A larger span
 * means the same pixel width represents a wider arc, so the unwrapped result
 * is stretched more at the edges (stronger de-curving).
 */
object ArcEstimator {
    fun estimate(
        corners: QuadCorners,
        thetaSpan: Float,
        minOutputWidth: Int = 480,
        maxOutputWidth: Int = 2400,
        minOutputHeight: Int = 240,
        maxOutputHeight: Int = 1800,
    ): ArcEstimate {
        require(thetaSpan > 0f) { "thetaSpan must be positive" }
        // The visible arc cannot exceed a full half-cylinder on each side.
        val span = thetaSpan.coerceIn(0.05f, (PI.toFloat() * 0.98f))

        // Average the top and bottom edge geometry so the cylinder is placed at
        // the centroid of the selection rather than biased toward one edge.
        val topBounds = corners.horizontalBounds(0f)
        val bottomBounds = corners.horizontalBounds(1f)
        val centerX = (topBounds.centerX + bottomBounds.centerX) / 2f
        val halfWidth = (topBounds.halfWidth + bottomBounds.halfWidth) / 2f

        // radius is derived so that radius * sin(thetaSpan/2) == halfWidth,
        // i.e. the left/right edges land exactly on the chosen corner columns.
        val halfSpan = span / 2f
        val radius = (halfWidth / sin(halfSpan)).coerceAtLeast(1f)

        val thetaStart = -halfSpan
        val thetaEnd = halfSpan

        // Output width equals true arc length so horizontal sampling is uniform
        // on the cylinder surface.
        val arcWidth = (radius * span).roundToInt().coerceIn(minOutputWidth, maxOutputWidth)

        // Output height is the average vertical span of the two edges.
        val topHeight = abs(corners.tr.y - corners.tl.y)
        val bottomHeight = abs(corners.br.y - corners.bl.y)
        val avgHeight = max(topHeight, bottomHeight)
        val outputHeight = avgHeight.roundToInt().coerceIn(minOutputHeight, maxOutputHeight)

        return ArcEstimate(
            centerX = centerX,
            radius = radius,
            thetaStart = thetaStart,
            thetaEnd = thetaEnd,
            outputWidth = arcWidth,
            outputHeight = outputHeight,
        )
    }
}
