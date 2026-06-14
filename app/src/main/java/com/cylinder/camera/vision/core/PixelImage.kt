package com.cylinder.camera.vision.core

import kotlin.math.floor
import kotlin.math.roundToInt

data class PixelImage(
    val width: Int,
    val height: Int,
    val pixels: IntArray,
) {
    init {
        require(width > 0) { "width must be positive" }
        require(height > 0) { "height must be positive" }
        require(pixels.size == width * height) { "pixels size must match width * height" }
    }

    operator fun get(x: Int, y: Int): Int = pixels[y * width + x]

    operator fun set(x: Int, y: Int, color: Int) {
        pixels[y * width + x] = color
    }

    fun copyMutable(): PixelImage = copy(pixels = pixels.copyOf())

    fun bilinearSample(x: Float, y: Float, outOfBoundsColor: Int = TRANSPARENT): Int {
        if (x < 0f || y < 0f || x > width - 1 || y > height - 1) {
            return outOfBoundsColor
        }

        val x0 = floor(x).toInt()
        val y0 = floor(y).toInt()
        val x1 = (x0 + 1).coerceAtMost(width - 1)
        val y1 = (y0 + 1).coerceAtMost(height - 1)
        val tx = x - x0
        val ty = y - y0

        val top = blendArgb(this[x0, y0], this[x1, y0], tx)
        val bottom = blendArgb(this[x0, y1], this[x1, y1], tx)
        return blendArgb(top, bottom, ty)
    }

    companion object {
        const val TRANSPARENT: Int = 0x00000000
        const val WHITE: Int = -0x1

        fun solid(width: Int, height: Int, color: Int): PixelImage =
            PixelImage(width, height, IntArray(width * height) { color })

        fun empty(width: Int, height: Int, color: Int = TRANSPARENT): PixelImage =
            solid(width, height, color)
    }
}

internal fun blendArgb(left: Int, right: Int, t: Float): Int {
    val clamped = t.coerceIn(0f, 1f)
    val a = lerp(left.alpha(), right.alpha(), clamped)
    val r = lerp(left.red(), right.red(), clamped)
    val g = lerp(left.green(), right.green(), clamped)
    val b = lerp(left.blue(), right.blue(), clamped)
    return argb(a, r, g, b)
}

internal fun argb(alpha: Int, red: Int, green: Int, blue: Int): Int =
    (alpha.coerceIn(0, 255) shl 24) or
        (red.coerceIn(0, 255) shl 16) or
        (green.coerceIn(0, 255) shl 8) or
        blue.coerceIn(0, 255)

internal fun Int.alpha(): Int = (this ushr 24) and 0xFF
internal fun Int.red(): Int = (this ushr 16) and 0xFF
internal fun Int.green(): Int = (this ushr 8) and 0xFF
internal fun Int.blue(): Int = this and 0xFF

internal fun Int.luminance(): Int =
    (0.299f * red() + 0.587f * green() + 0.114f * blue()).roundToInt()

private fun lerp(start: Int, end: Int, t: Float): Int =
    (start + (end - start) * t).roundToInt().coerceIn(0, 255)
