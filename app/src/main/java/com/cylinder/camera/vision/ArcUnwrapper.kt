package com.cylinder.camera.vision

import android.graphics.Bitmap
import com.cylinder.camera.vision.core.ArcEstimator
import com.cylinder.camera.vision.core.ArcUnwrapCore

/**
 * Android-facing entry point for the four-corner cylindrical arc unwrap.
 *
 * Estimates the arc geometry from [params] (corner span + thetaSpan) and runs
 * the inverse-map sampler. Replaces the previous [CylinderUnwrapper].
 */
object ArcUnwrapper {
    fun unwrap(source: Bitmap, params: UnwrapParams): Bitmap {
        // Let the estimator derive the arc-length output width from the corner
        // span; only the height is caller-specified.
        val estimate = ArcEstimator.estimate(
            corners = params.corners,
            thetaSpan = params.thetaSpan,
            minOutputHeight = params.outputHeight,
            maxOutputHeight = params.outputHeight,
        )
        return ArcUnwrapCore.unwrap(
            source = source.toPixelImage(),
            centerX = estimate.centerX,
            radius = estimate.radius,
            thetaStart = estimate.thetaStart,
            thetaEnd = estimate.thetaEnd,
            corners = params.corners,
            outputWidth = estimate.outputWidth,
            outputHeight = estimate.outputHeight,
        ).toBitmap()
    }
}
