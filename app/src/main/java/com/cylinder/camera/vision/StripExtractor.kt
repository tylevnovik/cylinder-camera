package com.cylinder.camera.vision

import android.graphics.Bitmap
import com.cylinder.camera.vision.core.StripCore

object StripExtractor {
    fun extractCenterStrip(
        source: Bitmap,
        topY: Int,
        bottomY: Int,
        widthRatio: Float = 0.15f,
    ): Bitmap {
        return StripCore.extractCenterStrip(
            source = source.toPixelImage(),
            topY = topY,
            bottomY = bottomY,
            widthRatio = widthRatio,
        ).toBitmap()
    }
}
