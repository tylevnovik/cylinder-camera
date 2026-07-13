package com.cylinder.camera.vision.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

object StripCore {
    fun extractCenterStrip(
        source: PixelImage,
        topY: Int,
        bottomY: Int,
        widthRatio: Float,
    ): PixelImage {
        val stripWidth = (source.width * widthRatio.coerceIn(0.05f, 1f))
            .roundToInt()
            .coerceIn(1, source.width)
        val startX = ((source.width - stripWidth) / 2).coerceAtLeast(0)
        val startY = topY.coerceIn(0, source.height - 1)
        val endY = bottomY.coerceIn(startY + 1, source.height)
        val output = PixelImage.empty(stripWidth, endY - startY)

        for (y in 0 until output.height) {
            for (x in 0 until output.width) {
                output[x, y] = source[startX + x, startY + y]
            }
        }

        return output
    }

    fun stitch(strips: List<PixelImage>, overlapRatio: Float = 0.2f): PixelImage {
        require(strips.isNotEmpty()) { "strips must not be empty" }
        if (strips.size == 1) return strips.first().copyMutable()

        val height = strips.minOf { it.height }
        val overlap = (strips.minOf { it.width } * overlapRatio.coerceIn(0f, 0.8f))
            .roundToInt()
            .coerceAtLeast(0)
        val outputWidth = strips.first().width + strips.drop(1).sumOf { it.width - overlap }
        val output = PixelImage.empty(outputWidth, height)

        copyStrip(strips.first(), output, destinationX = 0, yBase = 0, height = height)
        var cursor = strips.first().width
        for (strip in strips.drop(1)) {
            val startX = cursor - overlap
            for (y in 0 until height) {
                for (x in 0 until strip.width) {
                    val outputX = startX + x
                    if (x < overlap && overlap > 0) {
                        val t = (x + 1).toFloat() / (overlap + 1)
                        output[outputX, y] = blendArgb(output[outputX, y], strip[x, y], t)
                    } else {
                        output[outputX, y] = strip[x, y]
                    }
                }
            }
            cursor = startX + strip.width
        }

        return output
    }

    /**
     * Stitches strips using measured per-pair 2D offsets (arc-length X + vertical Y).
     *
     * Improvements over the naive feathered version:
     * - Sub-pixel Y shifts via bilinear row resampling.
     * - 5-frame median smoothing of per-pair Y offsets to reject jitter.
     * - Dynamic-programming minimum-error seam in each overlap, preserving
     *   sharp text edges better than linear feathering.
     * - Closed-loop aware: when accumulated angle reaches 360°, find the best
     *   head/tail seam by NCC and blend only there instead of blurring the
     *   whole overlap.
     */
    fun stitchWithOffsets(
        strips: List<PixelImage>,
        offsetsX: List<Int>,
        offsetsY: List<Float> = List(offsetsX.size) { 0f },
        isClosed: Boolean = false,
        radius: Float = 0f,
    ): PixelImage {
        require(strips.isNotEmpty()) { "strips must not be empty" }
        if (strips.size == 1) return strips.first().copyMutable()
        require(offsetsX.size == strips.size - 1) {
            "offsetsX size ${offsetsX.size} must equal strips size - 1"
        }
        require(offsetsY.size == strips.size - 1) {
            "offsetsY size ${offsetsY.size} must equal strips size - 1"
        }

        val stripH = strips.minOf { it.height }
        val n = strips.size

        // Left edge of each strip in output coordinates (integer X only).
        val leftEdges = IntArray(n)
        for (i in 1 until n) {
            leftEdges[i] = leftEdges[i - 1] + offsetsX[i - 1]
        }

        // Smooth Y offsets then build cumulative drift.
        val smoothDy = smoothYDrift(offsetsY, window = 5)
        val cumY = FloatArray(n)
        for (i in 1 until n) {
            cumY[i] = cumY[i - 1] + smoothDy[i - 1]
        }

        // Loop vertical drift correction: spread residual Y error across frames.
        if (isClosed && n > 1) {
            val totalDriftY = cumY[n - 1]
            for (i in 0 until n) {
                cumY[i] -= i * totalDriftY / (n - 1)
            }
        }

        val minCy = cumY.min()
        val yBases = FloatArray(n) { cumY[it] - minCy }
        val yBaseInt = IntArray(n) { yBases[it].roundToInt() }
        val yFrac = FloatArray(n) { yBases[it] - yBaseInt[it] }

        val outputWidth = leftEdges[n - 1] + strips[n - 1].width
        val outputHeight = stripH + (yBases.max() - yBases.min()).roundToInt()
        val output = PixelImage.empty(outputWidth, outputHeight)

        // Pre-shift strips vertically by fractional Y for sub-pixel alignment.
        val shiftedStrips = Array(n) { i -> verticalShift(strips[i], yFrac[i], stripH) }

        // Place first strip.
        copyStrip(shiftedStrips[0], output, destinationX = 0, yBase = yBaseInt[0], height = stripH)

        // Place each subsequent strip with DP seam blending.
        for (i in 1 until n) {
            val strip = shiftedStrips[i]
            val left = leftEdges[i]
            val yBase = yBaseInt[i]
            val dx = offsetsX[i - 1]
            val sw = strip.width
            val ov = sw - dx

            if (left >= outputWidth || yBase < 0 || yBase >= outputHeight) continue

            if (ov <= 0) {
                val x1 = min(left + sw, outputWidth)
                copyStrip(strip, output, destinationX = left, yBase = yBase, width = x1 - left, height = stripH)
                continue
            }

            val overlapW = min(min(ov, sw), outputWidth - left)
            if (overlapW <= 0) {
                val x1 = min(left + sw, outputWidth)
                copyStrip(strip, output, destinationX = left, yBase = yBase, width = x1 - left, height = stripH)
                continue
            }

            val prevOverlap = extractOverlap(output, left, yBase, overlapW, stripH)
            val currOverlap = extractOverlap(strip, 0, 0, overlapW, stripH)
            val alpha = minimumErrorSeamAlpha(prevOverlap, currOverlap, overlapW, stripH, feather = 8)

            // Blend overlap.
            for (y in 0 until stripH) {
                val outY = y + yBase
                if (outY < 0 || outY >= outputHeight) continue
                for (x in 0 until overlapW) {
                    val outX = left + x
                    if (outX < 0 || outX >= outputWidth) continue
                    val prev = output[outX, outY]
                    val curr = strip[x, y]
                    output[outX, outY] = blendArgb(prev, curr, alpha[y * overlapW + x])
                }
            }

            // Copy non-overlapping right part.
            if (left + overlapW < outputWidth) {
                val rightW = min(sw - overlapW, outputWidth - left - overlapW)
                copyStrip(
                    strip,
                    output,
                    destinationX = left + overlapW,
                    yBase = yBase,
                    srcX = overlapW,
                    width = rightW,
                    height = stripH,
                )
            }
        }

        // Closed-loop head/tail blend.
        return if (isClosed && radius > 0f) {
            closureBlendWithSeam(output, radius, feather = 16)
        } else {
            output
        }
    }

    /** Shift image vertically by fractional dy using bilinear row interpolation. */
    private fun verticalShift(image: PixelImage, dy: Float, outHeight: Int): PixelImage {
        val w = image.width
        val h = image.height
        val out = PixelImage.empty(w, outHeight)
        for (y in 0 until outHeight) {
            val sy = y - dy
            if (sy < 0 || sy > h - 1) {
                for (x in 0 until w) {
                    out[x, y] = PixelImage.TRANSPARENT
                }
                continue
            }
            val y0 = sy.toInt()
            val y1 = min(y0 + 1, h - 1)
            val t = sy - y0
            for (x in 0 until w) {
                out[x, y] = blendArgb(image[x, y0], image[x, y1], t)
            }
        }
        return out
    }

    /** Median-smooth per-pair Y offsets to reject single-frame jitter. */
    private fun smoothYDrift(offsets: List<Float>, window: Int): List<Float> {
        val n = offsets.size
        val half = window / 2
        return List(n) { i ->
            val lo = max(0, i - half)
            val hi = min(n, i + half + 1)
            offsets.subList(lo, hi).sorted().let {
                it[it.size / 2]
            }
        }
    }

    /** Extract a rectangular region from [image] starting at (srcX, srcY). */
    private fun extractOverlap(image: PixelImage, srcX: Int, srcY: Int, w: Int, h: Int): IntArray {
        val out = IntArray(w * h)
        for (y in 0 until h) {
            val iy = srcY + y
            for (x in 0 until w) {
                val ix = srcX + x
                out[y * w + x] = if (ix in 0 until image.width && iy in 0 until image.height) {
                    image[ix, iy]
                } else {
                    PixelImage.TRANSPARENT
                }
            }
        }
        return out
    }

    /**
     * Find a smooth vertical seam in the overlap via dynamic programming.
     * Returns an alpha array of size H*W where 0 = keep prev, 1 = keep curr,
     * with a linear feather transition around the seam.
     */
    private fun minimumErrorSeamAlpha(prev: IntArray, curr: IntArray, width: Int, height: Int, feather: Int): FloatArray {
        if (width < 3) {
            return FloatArray(width * height) { x ->
                (x % width + 1).toFloat() / (width + 1)
            }
        }

        val cost = FloatArray(height * width)
        for (y in 0 until height) {
            for (x in 0 until width) {
                cost[y * width + x] = colorDiff(prev[y * width + x], curr[y * width + x])
            }
        }

        // Forward DP.
        for (y in 1 until height) {
            for (x in 0 until width) {
                val prevRowBase = (y - 1) * width
                var best = cost[prevRowBase + x]
                if (x > 0) best = min(best, cost[prevRowBase + x - 1])
                if (x < width - 1) best = min(best, cost[prevRowBase + x + 1])
                cost[y * width + x] += best
            }
        }

        // Backtrack seam.
        val seam = IntArray(height)
        seam[height - 1] = (0 until width).minByOrNull { cost[(height - 1) * width + it] } ?: width / 2
        for (y in height - 2 downTo 0) {
            val x = seam[y + 1]
            val rowBase = y * width
            val candidates = mutableListOf(x)
            if (x > 0) candidates.add(x - 1)
            if (x < width - 1) candidates.add(x + 1)
            seam[y] = candidates.minByOrNull { cost[rowBase + it] } ?: x
        }

        // Clamp seam away from edges and build alpha ramp.
        val alpha = FloatArray(height * width)
        val safeFeather = min(feather, max(1, width / 4))
        for (y in 0 until height) {
            val s = seam[y].coerceIn(safeFeather, width - safeFeather - 1)
            for (x in 0 until width) {
                alpha[y * width + x] = ((x - (s - safeFeather)).toFloat() / (2 * safeFeather + 1)).coerceIn(0f, 1f)
            }
        }
        return alpha
    }

    private fun colorDiff(a: Int, b: Int): Float {
        val dr = (a.red() - b.red()).toFloat()
        val dg = (a.green() - b.green()).toFloat()
        val db = (a.blue() - b.blue()).toFloat()
        return abs(dr) + abs(dg) + abs(db)
    }

    /** Find best head/tail closure offset around target_w = 2*pi*r using NCC on luminance. */
    private fun findBestClosureOffset(pano: PixelImage, radius: Float, searchRange: Int): Int {
        val targetW = (2 * PI * radius).roundToInt()
        val w = pano.width
        if (w <= targetW + searchRange) return 0
        val overlapW = min(min(searchRange, targetW / 4), w - targetW)
        if (overlapW < 10) return 0

        val headLum = FloatArray(overlapW * pano.height)
        for (y in 0 until pano.height) {
            for (x in 0 until overlapW) {
                headLum[y * overlapW + x] = pano[x, y].luminance().toFloat()
            }
        }
        val headMean = headLum.average().toFloat()

        var bestScore = Float.NEGATIVE_INFINITY
        var bestOffset = 0
        for (off in -searchRange..searchRange) {
            val tailX0 = targetW + off
            val tailX1 = tailX0 + overlapW
            if (tailX0 < 0 || tailX1 > w) continue

            val tailLum = FloatArray(overlapW * pano.height)
            for (y in 0 until pano.height) {
                for (x in 0 until overlapW) {
                    tailLum[y * overlapW + x] = pano[tailX0 + x, y].luminance().toFloat()
                }
            }
            val tailMean = tailLum.average().toFloat()

            var num = 0.0
            var varH = 0.0
            var varT = 0.0
            for (i in headLum.indices) {
                val dh = headLum[i] - headMean
                val dt = tailLum[i] - tailMean
                num += dh * dt
                varH += dh * dh
                varT += dt * dt
            }
            val denom = sqrt(varH * varT)
            val score = if (denom < 1e-6) 0f else (num / denom).toFloat()
            if (score > bestScore) {
                bestScore = score
                bestOffset = off
            }
        }
        return bestOffset
    }

    /** Trim closed panorama to best 360° seam using DP minimum-error seam. */
    private fun closureBlendWithSeam(pano: PixelImage, radius: Float, feather: Int): PixelImage {
        val targetW = (2 * PI * radius).roundToInt()
        val offset = findBestClosureOffset(pano, radius, searchRange = 60)
        val seamX = targetW + offset
        if (seamX <= 0 || seamX >= pano.width) {
            return cropWidth(pano, targetW.coerceAtLeast(1))
        }

        val overlapW = pano.width - seamX
        if (overlapW < 3) {
            return cropWidth(pano, seamX)
        }

        val headOv = extractOverlap(pano, seamX - overlapW, 0, overlapW, pano.height)
        val tailOv = extractOverlap(pano, seamX, 0, overlapW, pano.height)
        val alpha = minimumErrorSeamAlpha(headOv, tailOv, overlapW, pano.height, feather)

        val out = PixelImage.empty(seamX, pano.height)
        // Copy non-overlap region.
        for (y in 0 until pano.height) {
            for (x in 0 until seamX - overlapW) {
                out[x, y] = pano[x, y]
            }
        }
        // Blend overlap region.
        for (y in 0 until pano.height) {
            val base = y * overlapW
            for (x in 0 until overlapW) {
                val outX = seamX - overlapW + x
                out[outX, y] = blendArgb(headOv[base + x], tailOv[base + x], alpha[base + x])
            }
        }
        return out
    }

    private fun cropWidth(image: PixelImage, newWidth: Int): PixelImage {
        val w = min(newWidth, image.width)
        val out = PixelImage.empty(w, image.height)
        for (y in 0 until image.height) {
            for (x in 0 until w) {
                out[x, y] = image[x, y]
            }
        }
        return out
    }

    private fun copyStrip(
        strip: PixelImage,
        output: PixelImage,
        destinationX: Int,
        yBase: Int,
        height: Int,
        srcX: Int = 0,
        width: Int = strip.width - srcX,
    ) {
        val copyW = min(min(width, strip.width - srcX), output.width - destinationX)
        if (copyW <= 0) return
        for (y in 0 until height) {
            val outY = yBase + y
            if (outY < 0 || outY >= output.height) continue
            for (x in 0 until copyW) {
                output[destinationX + x, outY] = strip[srcX + x, y]
            }
        }
    }
}
