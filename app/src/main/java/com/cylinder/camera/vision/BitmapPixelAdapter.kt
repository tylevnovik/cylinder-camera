package com.cylinder.camera.vision

import android.graphics.Bitmap
import com.cylinder.camera.vision.core.PixelImage

internal fun Bitmap.toPixelImage(): PixelImage {
    val argb = IntArray(width * height)
    getPixels(argb, 0, width, 0, 0, width, height)
    return PixelImage(width = width, height = height, pixels = argb)
}

internal fun PixelImage.toBitmap(): Bitmap {
    val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
    bitmap.setPixels(pixels, 0, width, 0, 0, width, height)
    return bitmap
}
