package com.cylinder.camera.vision

import android.graphics.Bitmap
import com.cylinder.camera.vision.core.CylinderUnwrapCore

object CylinderUnwrapper {
    fun unwrap(source: Bitmap, params: CylinderParams): Bitmap {
        return CylinderUnwrapCore.unwrap(
            source = source.toPixelImage(),
            centerX = params.centerX,
            radius = params.radius,
            topY = params.topY,
            bottomY = params.bottomY,
            thetaStart = params.thetaStart,
            thetaEnd = params.thetaEnd,
            outputWidth = params.outputWidth,
            outputHeight = params.outputHeight,
            verticalPerspective = params.verticalPerspective,
        ).toBitmap()
    }
}
