package com.cylinder.camera.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View
import kotlin.math.min

/**
 * 360° scan coverage progress ring. Draws a dim full circle as the background
 * and a bright arc as the covered portion. The [progress] field accepts a
 * value in degrees (0..360) and is sampled on every UI-thread update from
 * the multi-scan screen, so reviewers can see how much of the cylinder
 * surface has been captured so far.
 */
class ScanProgressRing(context: Context) : View(context) {

    /** Current coverage angle in degrees, clamped to [0, 360]. */
    var angleDeg: Float = 0f
        set(value) {
            field = value.coerceIn(0f, 360f)
            invalidate()
        }

    /** Optional label rendered under the angle (e.g. "本步 +12°"). */
    var hint: String = ""
        set(value) {
            field = value
            invalidate()
        }

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 14f
        color = Color.argb(70, 62, 166, 255)
    }

    private val fgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 14f
        color = Color.rgb(62, 166, 255)
        strokeCap = Paint.Cap.ROUND
    }

    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 36f
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }

    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(200, 245, 247, 250)
        textSize = 16f
        textAlign = Paint.Align.CENTER
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val cx = width / 2f
        val cy = height / 2f
        val stroke = bgPaint.strokeWidth
        val r = (min(width, height) / 2f) - stroke / 2f - 4f
        canvas.drawCircle(cx, cy, r, bgPaint)
        canvas.drawArc(
            cx - r, cy - r, cx + r, cy + r,
            -90f,
            angleDeg,
            false,
            fgPaint,
        )
        val label = "${angleDeg.toInt()}°"
        canvas.drawText(label, cx, cy + labelPaint.textSize / 3f, labelPaint)
        if (hint.isNotEmpty()) {
            canvas.drawText(
                hint,
                cx,
                cy + labelPaint.textSize / 3f + hintPaint.textSize + 6f,
                hintPaint,
            )
        }
    }
}
