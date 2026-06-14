package com.cylinder.camera.vision

data class CylinderParams(
    val centerX: Float,
    val radius: Float,
    val topY: Float,
    val bottomY: Float,
    val thetaStart: Float,
    val thetaEnd: Float,
    val outputWidth: Int,
    val outputHeight: Int,
    val verticalPerspective: Float = 0f,
)
