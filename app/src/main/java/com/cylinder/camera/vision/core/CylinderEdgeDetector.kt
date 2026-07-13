package com.cylinder.camera.vision.core

import kotlin.math.abs

/**
 * Auto-detects cylinder left/right/top/bottom edges via gradient analysis.
 *
 * The cylinder-to-background transition produces strong horizontal brightness
 * gradients at the left and right edges, and strong vertical gradients at the
 * top/bottom label boundaries. By finding these peaks we recover the cylinder
 * bounds without manual calibration.
 *
 * This is critical for the multi-frame pipeline: a wrong radius causes arc
 * strips to sample background pixels, which destroys NCC alignment.
 */
object CylinderEdgeDetector {

    /**
     * Detects cylinder geometry from a single frame.
     *
     * @return [CylinderGeometry] with detected centerX/radius/topY/bottomY,
     *   or null if lateral edges cannot be found.
     */
    fun detect(image: PixelImage): CylinderGeometry? {
        val left = findVerticalEdge(image, fromLeft = true) ?: return null
        val right = findVerticalEdge(image, fromLeft = false) ?: return null
        if (right - left < 50) return null

        val (topY, bottomY) = findHorizontalEdges(image)
        val shrink = (bottomY - topY) * 0.01f

        val centerX = (left + right) / 2f
        val radius = (right - left) / 2f
        return CylinderGeometry(
            centerX = centerX,
            radius = radius,
            topY = (topY + shrink).coerceIn(0f, image.height - 2f),
            bottomY = (bottomY - shrink).coerceIn(topY + 1f, image.height - 1f),
        )
    }

    /**
     * Computes a temporally-robust shared geometry from a sequence of frames.
     * Samples every [step] frames, rejects samples whose center/radius deviate
     * strongly from the median, then returns median geometry.
     */
    fun detectRobust(frames: List<PixelImage>, step: Int = 5): CylinderGeometry? {
        val samples = frames.filterIndexed { index, _ -> index % step == 0 }
            .mapNotNull { detect(it) }
        if (samples.isEmpty()) return null
        if (samples.size == 1) return samples.first()

        val centers = samples.map { it.centerX }.sorted()
        val radii = samples.map { it.radius }.sorted()
        val medC = centers[centers.size / 2]
        val medR = radii[radii.size / 2]
        val inliers = samples.filter {
            abs(it.centerX - medC) < medR * 0.5f && abs(it.radius - medR) < medR * 0.4f
        }
        val clean = if (inliers.isNotEmpty()) inliers else samples

        val cx = clean.map { it.centerX }.sorted().let { it[it.size / 2] }
        val r = clean.map { it.radius }.sorted().let { it[it.size / 2] }
        val top = clean.map { it.topY }.sorted().let { it[it.size / 2] }
        val bottom = clean.map { it.bottomY }.sorted().let { it[it.size / 2] }
        return CylinderGeometry(cx, r, top, bottom)
    }

    /**
     * Finds the strongest horizontal-gradient edge from one side.
     *
     * @param fromLeft true to scan left→right for the left edge, false to scan
     *   right→left for the right edge.
     */
    private fun findVerticalEdge(image: PixelImage, fromLeft: Boolean): Int? {
        val w = image.width
        val h = image.height
        val midStart = (h * 0.25f).toInt()
        val midEnd = (h * 0.75f).toInt()

        // Column gradient sum over middle rows.
        val colGrad = FloatArray(w - 1)
        for (y in midStart until midEnd) {
            for (x in 0 until w - 1) {
                val lumLeft = image[x, y].luminance()
                val lumRight = image[x + 1, y].luminance()
                colGrad[x] = colGrad[x] + abs(lumRight - lumLeft)
            }
        }

        // Smooth with a 7-tap box filter to reduce noise spikes.
        val smoothed = FloatArray(w - 1)
        for (i in colGrad.indices) {
            var sum = 0f
            var count = 0
            for (k in -3..3) {
                val idx = i + k
                if (idx in colGrad.indices) {
                    sum += colGrad[idx]
                    count++
                }
            }
            smoothed[i] = sum / count
        }

        val threshold = smoothed.maxOrNull()?.let { it * 0.25f } ?: return null

        return if (fromLeft) {
            for (x in 0 until w / 2) {
                if (smoothed[x] > threshold) return x
            }
            null
        } else {
            for (x in w - 2 downTo w / 2) {
                if (smoothed[x] > threshold) return x
            }
            null
        }
    }

    /**
     * Finds top/bottom label edges from vertical gradient summed over rows.
     *
     * Scans from the respective image borders toward the center and picks the
     * first strong edge. This avoids latching onto the strongest internal
     * gradient (e.g. patterns on the label) and preserves label content at the
     * top/bottom. Falls back to 10%/90% height if no edge is found.
     */
    private fun findHorizontalEdges(image: PixelImage): Pair<Float, Float> {
        val h = image.height
        val w = image.width

        // Row gradient: sum of |I(y+1) - I(y)| across columns.
        val rowGrad = FloatArray(h - 1)
        for (y in 0 until h - 1) {
            var sum = 0f
            for (x in 0 until w) {
                sum += abs(image[x, y + 1].luminance() - image[x, y].luminance())
            }
            rowGrad[y] = sum
        }

        // Smooth with 11-tap box filter.
        val smoothed = FloatArray(h - 1)
        for (i in rowGrad.indices) {
            var sum = 0f
            var count = 0
            for (k in -5..5) {
                val idx = i + k
                if (idx in rowGrad.indices) {
                    sum += rowGrad[idx]
                    count++
                }
            }
            smoothed[i] = sum / count
        }

        val maxVal = smoothed.maxOrNull() ?: 0f
        val threshold = maxVal * 0.10f
        val fallbackTop = h * 0.10f
        val fallbackBottom = h * 0.90f
        if (maxVal == 0f) return fallbackTop to fallbackBottom

        // Top edge: first strong peak scanning downward from the top.
        var topPeak: Int? = null
        for (y in 0 until h / 2) {
            if (smoothed[y] > threshold) {
                topPeak = y
                break
            }
        }

        // Bottom edge: first strong peak scanning upward from the bottom.
        var bottomPeak: Int? = null
        for (y in h - 2 downTo h / 2) {
            if (smoothed[y] > threshold) {
                bottomPeak = y
                break
            }
        }

        val topY = if (topPeak != null && smoothed[topPeak] > threshold) topPeak.toFloat() else fallbackTop
        val bottomY = if (bottomPeak != null && bottomPeak > topY) bottomPeak.toFloat() else fallbackBottom
        return topY.coerceIn(0f, h - 2f) to bottomY.coerceIn(topY + 1f, h - 1f)
    }
}
