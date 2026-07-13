package com.cylinder.camera.vision

import com.cylinder.camera.vision.core.QuadCorners

/**
 * Parameters for the four-corner cylindrical arc unwrap.
 *
 * Replaces the previous [CylinderParams] (centerX/radius/theta/verticalPerspective).
 * The geometry is now defined entirely by four independent corner points plus
 * the visible arc half-span the user wants to invert. radius/theta are derived
 * from these by [com.cylinder.camera.vision.core.ArcEstimator].
 */
data class UnwrapParams(
    val corners: QuadCorners,
    val thetaSpan: Float,
    val outputWidth: Int,
    val outputHeight: Int,
)
