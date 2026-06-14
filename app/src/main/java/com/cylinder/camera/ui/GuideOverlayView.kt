package com.cylinder.camera.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View

class GuideOverlayView(context: Context) : View(context) {
    private val centerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(230, 62, 166, 255)
        strokeWidth = 3f
    }
    private val boundaryPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(180, 255, 255, 255)
        strokeWidth = 2f
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val centerX = width / 2f
        val left = width * 0.25f
        val right = width * 0.75f
        val top = height * 0.25f
        val bottom = height * 0.75f

        canvas.drawLine(centerX, 0f, centerX, height.toFloat(), centerPaint)
        canvas.drawLine(left, top, left, bottom, boundaryPaint)
        canvas.drawLine(right, top, right, bottom, boundaryPaint)
        canvas.drawLine(left, top, right, top, boundaryPaint)
        canvas.drawLine(left, bottom, right, bottom, boundaryPaint)
    }
}
