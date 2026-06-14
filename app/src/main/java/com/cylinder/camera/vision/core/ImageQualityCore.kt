package com.cylinder.camera.vision.core

import kotlin.math.abs

object ImageQualityCore {
    fun calculateSharpness(source: PixelImage): Float {
        if (source.width < 2 || source.height < 2) return 0f

        var sum = 0.0
        var count = 0
        for (y in 0 until source.height - 1) {
            for (x in 0 until source.width - 1) {
                val current = source[x, y].luminance()
                val dx = source[x + 1, y].luminance() - current
                val dy = source[x, y + 1].luminance() - current
                sum += (dx * dx + dy * dy).toDouble()
                count++
            }
        }

        return if (count == 0) 0f else (sum / count).toFloat()
    }

    fun calculateExposureScore(source: PixelImage): Float {
        var luminanceSum = 0L
        var clipped = 0
        for (color in source.pixels) {
            val luminance = color.luminance()
            luminanceSum += luminance
            if (luminance <= 8 || luminance >= 247) clipped++
        }

        val mean = luminanceSum.toFloat() / source.pixels.size
        val balance = 1f - (abs(mean - 128f) / 128f)
        val clippedPenalty = clipped.toFloat() / source.pixels.size * 0.5f
        return (balance - clippedPenalty).coerceIn(0f, 1f)
    }
}
