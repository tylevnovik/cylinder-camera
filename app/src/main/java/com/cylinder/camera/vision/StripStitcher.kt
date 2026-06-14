package com.cylinder.camera.vision

import android.graphics.Bitmap
import com.cylinder.camera.vision.core.StripCore

object StripStitcher {
    fun stitch(
        strips: List<Bitmap>,
        overlapRatio: Float = 0.2f,
    ): Bitmap {
        return StripCore.stitch(
            strips = strips.map { it.toPixelImage() },
            overlapRatio = overlapRatio,
        ).toBitmap()
    }
}
