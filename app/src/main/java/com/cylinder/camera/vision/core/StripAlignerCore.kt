package com.cylinder.camera.vision.core

import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Aligns two arc-strips by 2D normalized cross-correlation (NCC) on luminance.
 *
 * Searches both X (arc-length / rotation direction) and Y (vertical drift from
 * hand shake or bottle tilt) directions. The Y search is critical: even a few
 * pixels of vertical offset between frames causes visible misalignment in the
 * stitched panorama if only X is aligned.
 *
 * Offset semantics:
 * - [offsetX] >= 0 means [curr] is rotated forward (left edge at [offsetX] px
 *   to the right of [prev]'s left edge).
 * - [offsetY] > 0 means [curr] is shifted down relative to [prev].
 *
 * NCC is chosen because (a) pure-color labels have no feature points, (b) it
 * is invariant to linear brightness drift, and (c) it is fast enough in pure
 * Kotlin for offline stitching and real-time guidance. A native NEON version
 * can replace this behind the same signature if profiling shows it's needed.
 */
object StripAlignerCore {
    data class AlignResult(
        val offsetX: Int,
        val offsetY: Int,
        val offsetYf: Float,
        val confidence: Float,
    ) {
        /** Backward-compatible X-only offset for callers that don't use Y. */
        val offsetPx: Int get() = offsetX
    }

    /**
     * 2D NCC alignment with sub-pixel Y refinement.
     *
     * @param searchRangeX max X offset to search (arc-length px), >= 0.
     * @param searchRangeY max |Y| offset to search (vertical drift px).
     */
    fun align(
        prev: PixelImage,
        curr: PixelImage,
        searchRangeX: Int,
        searchRangeY: Int = 20,
    ): AlignResult {
        val h = prev.height
        val prevLum = luminanceArray(prev)
        val currLum = luminanceArray(curr)

        var bestDx = 0
        var bestDy = 0
        var bestScore = -1f

        for (dy in -searchRangeY..searchRangeY) {
            for (dx in 0..searchRangeX) {
                val score = ncc2d(
                    prevLum, prev.width, h,
                    currLum, curr.width, curr.height,
                    dx, dy,
                )
                if (score > bestScore && score > 0f) {
                    bestScore = score
                    bestDx = dx
                    bestDy = dy
                }
            }
        }

        // Sub-pixel Y refinement via parabolic interpolation around bestDy.
        val fy = refineSubpixelY(prevLum, prev.width, h, currLum, curr.width, curr.height, bestDx, bestDy)
        return AlignResult(bestDx, bestDy, fy, bestScore.coerceAtLeast(0f))
    }

    private fun refineSubpixelY(
        aLum: IntArray, aW: Int, aH: Int,
        bLum: IntArray, bW: Int, bH: Int,
        dx: Int, iy: Int, radius: Int = 2,
    ): Float {
        val scores = FloatArray(2 * radius + 1)
        for (dy in -radius..radius) {
            scores[dy + radius] = ncc2d(aLum, aW, aH, bLum, bW, bH, dx, iy + dy)
        }
        val r = scores.indices.maxByOrNull { scores[it] } ?: radius
        if (r <= 0 || r >= scores.size - 1) return iy.toFloat()
        val a0 = scores[r - 1]
        val a1 = scores[r]
        val a2 = scores[r + 1]
        val denom = a0 + a2 - 2 * a1
        return if (kotlin.math.abs(denom) > 1e-6f) {
            val dySub = 0.5f * (a0 - a2) / denom
            iy + (r - radius) + dySub
        } else {
            iy + (r - radius).toFloat()
        }
    }

    private fun luminanceArray(image: PixelImage): IntArray {
        val out = IntArray(image.width * image.height)
        for (i in image.pixels.indices) out[i] = image.pixels[i].luminance()
        return out
    }

    /**
     * NCC score for 2D offset (dx, dy).
     *
     * Overlap region in prev: x in [max(0,dx), min(prevW, currW+dx)),
     * y in [max(0,dy), min(prevH, currH+dy)).
     * Corresponding region in curr: shifted by (-dx, -dy).
     */
    private fun ncc2d(
        aLum: IntArray, aW: Int, aH: Int,
        bLum: IntArray, bW: Int, bH: Int,
        dx: Int, dy: Int,
    ): Float {
        // X overlap
        val aXStart = maxOf(0, dx)
        val aXEnd = minOf(aW, bW + dx)
        val bXStart = maxOf(0, -dx)
        val overlapW = minOf(aXEnd - aXStart, bW - bXStart)
        if (overlapW < 3) return 0f

        // Y overlap
        val aYStart = maxOf(0, dy)
        val aYEnd = minOf(aH, bH + dy)
        val bYStart = maxOf(0, -dy)
        val overlapH = minOf(aYEnd - aYStart, bH - bYStart)
        if (overlapH < 1) return 0f

        val n = overlapW * overlapH

        // First pass: means
        var sumA = 0L
        var sumB = 0L
        for (row in 0 until overlapH) {
            val aRow = (aYStart + row) * aW + aXStart
            val bRow = (bYStart + row) * bW + bXStart
            for (col in 0 until overlapW) {
                sumA += aLum[aRow + col]
                sumB += bLum[bRow + col]
            }
        }
        val meanA = sumA.toFloat() / n
        val meanB = sumB.toFloat() / n

        // Second pass: numerator and variances
        var num = 0.0
        var varA = 0.0
        var varB = 0.0
        for (row in 0 until overlapH) {
            val aRow = (aYStart + row) * aW + aXStart
            val bRow = (bYStart + row) * bW + bXStart
            for (col in 0 until overlapW) {
                val da = aLum[aRow + col] - meanA
                val db = bLum[bRow + col] - meanB
                num += da * db
                varA += da * da
                varB += db * db
            }
        }
        val denom = sqrt(varA * varB)
        return if (denom < 1e-6) 0f else (num / denom).toFloat()
    }
}
