package com.cylinder.camera.data

import java.util.UUID

data class ScanSession(
    val id: String = UUID.randomUUID().toString(),
    val frames: List<ScanFrame>,
    val createdAt: Long = System.currentTimeMillis(),
)
