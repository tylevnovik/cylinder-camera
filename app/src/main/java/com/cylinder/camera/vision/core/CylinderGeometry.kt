package com.cylinder.camera.vision.core

/**
 * Shared cylinder geometry across all frames of one scan session.
 *
 * All frames are assumed to be captured with the phone fixed and the cylinder
 * rotating, so [centerX], [radius], [topY], [bottomY] are constant in image
 * space. The arc-strip extractor and the panorama builder both consume this.
 */
data class CylinderGeometry(
    val centerX: Float,
    val radius: Float,
    val topY: Float,
    val bottomY: Float,
) {
    init {
        require(radius > 0f) { "radius must be positive" }
        require(bottomY > topY) { "bottomY must be greater than topY" }
    }
}
