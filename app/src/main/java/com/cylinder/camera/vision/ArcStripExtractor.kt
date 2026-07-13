package com.cylinder.camera.vision

import android.graphics.Bitmap
import com.cylinder.camera.vision.core.ArcStripCore
import com.cylinder.camera.vision.core.CylinderGeometry

object ArcStripExtractor {
    fun extract(source: Bitmap, geometry: CylinderGeometry, thetaHalfWindow: Float): Bitmap =
        ArcStripCore.extract(source.toPixelImage(), geometry, thetaHalfWindow).toBitmap()
}
