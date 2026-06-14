package com.cylinder.camera.vision.core

import kotlin.math.roundToInt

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

        copyStrip(strips.first(), output, destinationX = 0, height = height)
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

    private fun copyStrip(strip: PixelImage, output: PixelImage, destinationX: Int, height: Int) {
        for (y in 0 until height) {
            for (x in 0 until strip.width) {
                output[destinationX + x, y] = strip[x, y]
            }
        }
    }
}
