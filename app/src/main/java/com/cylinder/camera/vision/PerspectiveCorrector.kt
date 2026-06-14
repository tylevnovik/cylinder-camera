package com.cylinder.camera.vision

import android.graphics.Bitmap
import android.graphics.PointF
import com.cylinder.camera.vision.core.PerspectiveCore

object PerspectiveCorrector {
    fun correct(
        source: Bitmap,
        points: List<PointF>,
        outputWidth: Int,
        outputHeight: Int,
    ): Bitmap {
        return PerspectiveCore.correct(
            source = source.toPixelImage(),
            points = points.map { it.x to it.y },
            outputWidth = outputWidth,
            outputHeight = outputHeight,
        ).toBitmap()
    }
}
