package com.cylinder.camera.vision

import android.graphics.Bitmap
import com.cylinder.camera.vision.core.StripAlignerCore

object StripAligner {
    fun align(
        prev: Bitmap,
        curr: Bitmap,
        searchRangeX: Int,
        searchRangeY: Int = 20,
    ): StripAlignerCore.AlignResult =
        StripAlignerCore.align(prev.toPixelImage(), curr.toPixelImage(), searchRangeX, searchRangeY)
}
