package com.cylinder.camera.data

import android.graphics.Bitmap
import java.util.UUID

data class ScanFrame(
    val id: String = UUID.randomUUID().toString(),
    val bitmap: Bitmap,
    val timestamp: Long = System.currentTimeMillis(),
    val sharpnessScore: Float,
    val exposureScore: Float,
    val selected: Boolean = true,
)
