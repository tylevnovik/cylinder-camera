package com.cylinder.camera.vision.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Result of building a panorama from multiple cylinder frames.
 *
 * @property panorama stitched and (if closed) tail-trimmed image
 * @property offsetsX per-pair left-edge offsets in arc-length px (size = frames - 1)
 * @property offsetsY per-pair vertical drift offsets in px (size = frames - 1)
 * @property confidences per-pair NCC confidence scores
 * @property accumulatedAngle total rotation covered, in radians (sum of offsetX/radius)
 * @property isClosed true when accumulated angle >= 2pi (full circle)
 */
data class PanoramaResult(
    val panorama: PixelImage,
    val offsetsX: List<Int>,
    val offsetsY: List<Float>,
    val confidences: List<Float>,
    val accumulatedAngle: Float,
    val isClosed: Boolean,
)

/**
 * Orchestrates the multi-frame arc synthesis pipeline:
 *
 *  1. Extract a narrow true-arc-length strip from each frame via [ArcStripCore].
 *     A temporally-robust shared geometry is estimated from sampled frames so
 *     that occasional mis-detections (e.g. background monitor edges) do not
 *     corrupt individual strips.
 *  2. Align each adjacent pair with [StripAlignerCore] to recover the
 *     per-pair offset (arc-length px) and vertical drift.
 *  3. Conservatively reject outliers: stuck/duplicate frames (dx <= 2) and
 *     abnormally large steps are replaced with a local median. The sequence is
 *     then normalized to exactly 360° when the capture clearly closed the
 *     circle, so the head/tail seam aligns without visible distortion.
 *  4. Stitch strips with [StripCore.stitchWithOffsets] which applies sub-pixel
 *     Y correction, DP minimum-error seams, and closed-loop head/tail blending.
 */
object PanoramaBuilder {
    private const val TWO_PI = (2.0 * PI).toFloat()
    private const val CLOSURE_THRESHOLD = 0.95f // 95% of 2pi counts as closed

    fun build(
        frames: List<PixelImage>,
        geometry: CylinderGeometry,
        thetaHalfWindow: Float,
        searchRange: Int,
    ): PanoramaResult {
        require(frames.isNotEmpty()) { "frames must not be empty" }

        // Robust shared geometry from temporal median of sampled frames.
        val robustGeometry = CylinderEdgeDetector.detectRobust(frames, step = 5) ?: geometry

        if (frames.size == 1) {
            val strip = ArcStripCore.extract(frames.first(), robustGeometry, thetaHalfWindow)
            return finalizeSingle(strip, robustGeometry)
        }

        // Optional per-frame geometry correction; fall back to robust geometry.
        val strips = frames.map { frame ->
            val geo = CylinderEdgeDetector.detect(frame) ?: robustGeometry
            ArcStripCore.extract(frame, geo, thetaHalfWindow)
        }

        val rawOffsetsX = mutableListOf<Int>()
        val rawOffsetsY = mutableListOf<Float>()
        val confidences = mutableListOf<Float>()

        for (i in 1 until strips.size) {
            val result = StripAlignerCore.align(strips[i - 1], strips[i], searchRange)
            rawOffsetsX.add(result.offsetX.coerceAtLeast(0))
            rawOffsetsY.add(result.offsetYf)
            confidences.add(result.confidence)
        }

        // Conservative outlier rejection + 360° normalization.
        val (offsetsX, offsetsY) = rejectAndNormalizeOffsets(
            rawOffsetsX,
            rawOffsetsY,
            confidences,
            robustGeometry.radius,
        )

        val accumulatedAngle = offsetsX.sumOf { it.toDouble() }.toFloat() / robustGeometry.radius
        val isClosed = accumulatedAngle >= TWO_PI * CLOSURE_THRESHOLD

        val panorama = StripCore.stitchWithOffsets(strips, offsetsX, offsetsY, isClosed, robustGeometry.radius)
        return PanoramaResult(
            panorama = panorama,
            offsetsX = offsetsX,
            offsetsY = offsetsY,
            confidences = confidences,
            accumulatedAngle = accumulatedAngle,
            isClosed = isClosed,
        )
    }

    /**
     * Replace stuck/duplicate pairs and abnormally large steps with local median,
     * clip remaining overshoot, then normalize to exactly 360° when appropriate.
     */
    private fun rejectAndNormalizeOffsets(
        offsetsX: List<Int>,
        offsetsY: List<Float>,
        confidences: List<Float>,
        radius: Float,
    ): Pair<List<Int>, List<Float>> {
        val n = offsetsX.size
        val dx = offsetsX.toMutableList()
        val dy = offsetsY.toMutableList()

        fun accDeg(): Float = dx.sumOf { it.toDouble() }.toFloat() * 180f / (PI.toFloat() * radius)

        fun localMedian(i: Int): Pair<Float, Float>? {
            val window = 4
            val lo = maxOf(0, i - window)
            val hi = minOf(n - 1, i + window)
            val idx = (lo..hi).filter { it != i && dx[it] > 2 }
            if (idx.isEmpty()) return null
            val medX = idx.map { dx[it] }.sorted().let { it[it.size / 2].toFloat() }
            val medY = idx.map { dy[it] }.sorted().let { it[it.size / 2] }
            return medX to medY
        }

        // High-confidence global median step (fallback reference).
        val goodSteps = dx.filterIndexed { i, v -> v > 2 && confidences[i] >= 0.5f }
        val robustStep = if (goodSteps.isNotEmpty()) goodSteps.sorted().let { it[it.size / 2] } else 30

        // First pass: stuck/duplicate frames.
        for (i in 0 until n) {
            if (dx[i] > 2) continue
            val median = localMedian(i)
            val medX = median?.first ?: robustStep.toFloat()
            val medY = median?.second ?: 0f
            dx[i] = medX.toInt()
            dy[i] = medY
        }

        // Second pass: abnormally large steps.
        val factor = 1.6f
        for (i in 0 until n) {
            if (dx[i] <= 2) continue
            val (medX, medY) = localMedian(i) ?: continue
            if (dx[i] > medX * factor) {
                dx[i] = medX.toInt()
                dy[i] = medY
            }
        }

        // Iterative overshoot clipping.
        val overshootDeg = 1.05f * 360f
        while (accDeg() > overshootDeg) {
            val maxIdx = dx.indices.maxByOrNull { dx[it] } ?: break
            if (dx[maxIdx] <= robustStep) break
            dx[maxIdx] = robustStep
        }

        // Normalize to exactly 360° when capture clearly closed the circle.
        val currentAcc = accDeg()
        if (currentAcc >= 0.95f * 360f) {
            val scale = 360f / currentAcc
            for (i in 0 until n) {
                dx[i] = maxOf(1, (dx[i] * scale).roundToInt())
            }
        }

        return dx to dy
    }

    private fun finalizeSingle(strip: PixelImage, geometry: CylinderGeometry): PanoramaResult {
        val stripAngle = strip.width.toFloat() / geometry.radius
        val isClosed = stripAngle >= TWO_PI * CLOSURE_THRESHOLD
        val panorama = if (isClosed) trimToFullCircle(strip, geometry) else strip
        return PanoramaResult(
            panorama = panorama,
            offsetsX = emptyList(),
            offsetsY = emptyList(),
            confidences = emptyList(),
            accumulatedAngle = stripAngle,
            isClosed = isClosed,
        )
    }

    private fun trimToFullCircle(image: PixelImage, geometry: CylinderGeometry): PixelImage {
        val targetWidth = (TWO_PI * geometry.radius).roundToInt().coerceAtLeast(1)
        val w = image.width.coerceAtMost(targetWidth)
        val out = PixelImage.empty(w, image.height)
        for (y in 0 until image.height) {
            for (x in 0 until w) {
                out[x, y] = image[x, y]
            }
        }
        return out
    }
}
