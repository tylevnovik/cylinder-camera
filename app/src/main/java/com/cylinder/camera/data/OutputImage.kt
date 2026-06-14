package com.cylinder.camera.data

import android.net.Uri

data class OutputImage(
    val uri: Uri,
    val fileName: String,
    val width: Int,
    val height: Int,
)
