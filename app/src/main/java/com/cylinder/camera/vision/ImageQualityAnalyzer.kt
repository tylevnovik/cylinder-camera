package com.cylinder.camera.vision

import android.graphics.Bitmap
import com.cylinder.camera.vision.core.ImageQualityCore

object ImageQualityAnalyzer {
    fun calculateSharpness(source: Bitmap): Float =
        ImageQualityCore.calculateSharpness(source.toPixelImage())

    fun calculateExposureScore(source: Bitmap): Float =
        ImageQualityCore.calculateExposureScore(source.toPixelImage())
}
