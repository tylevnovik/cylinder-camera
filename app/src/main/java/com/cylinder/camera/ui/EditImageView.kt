package com.cylinder.camera.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs

data class EditSelection(
    val rect: RectF,
    val centerX: Float,
)

class EditImageView(
    context: Context,
    private val bitmap: Bitmap,
) : View(context) {
    private val imageDest = RectF()
    private var imageScale = 1f
    private var offsetX = 0f
    private var offsetY = 0f
    private val selectionRect = RectF(
        bitmap.width * 0.18f,
        bitmap.height * 0.25f,
        bitmap.width * 0.82f,
        bitmap.height * 0.75f,
    )
    private var centerX = bitmap.width / 2f
    private var dragTarget = DragTarget.NONE
    var onSelectionChanged: ((EditSelection) -> Unit)? = null

    private val imagePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val shadePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(120, 0, 0, 0) }
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        strokeWidth = 4f
        style = Paint.Style.STROKE
    }
    private val accentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(62, 166, 255)
        strokeWidth = 5f
    }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(62, 166, 255)
        style = Paint.Style.FILL
    }

    val selection: EditSelection
        get() = EditSelection(RectF(selectionRect), centerX)

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        computeImageDestination()
        canvas.drawColor(Color.rgb(16, 20, 24))
        canvas.drawBitmap(bitmap, null, imageDest, imagePaint)

        val viewRect = imageRectToView(selectionRect)
        drawOutsideShade(canvas, viewRect)
        canvas.drawRect(viewRect, linePaint)

        val centerViewX = imageToViewX(centerX)
        canvas.drawLine(centerViewX, viewRect.top, centerViewX, viewRect.bottom, accentPaint)
        drawHandles(canvas, viewRect, centerViewX)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.actionMasked == MotionEvent.ACTION_DOWN) {
            parent.requestDisallowInterceptTouchEvent(true)
            dragTarget = chooseDragTarget(event.x, event.y)
            return true
        }
        if (event.actionMasked == MotionEvent.ACTION_MOVE) {
            updateSelection(event.x, event.y)
            invalidate()
            return true
        }
        if (event.actionMasked == MotionEvent.ACTION_UP || event.actionMasked == MotionEvent.ACTION_CANCEL) {
            dragTarget = DragTarget.NONE
            parent.requestDisallowInterceptTouchEvent(false)
            return true
        }
        return super.onTouchEvent(event)
    }

    private fun computeImageDestination() {
        if (width == 0 || height == 0) return
        imageScale = minOf(width.toFloat() / bitmap.width, height.toFloat() / bitmap.height)
        val drawWidth = bitmap.width * imageScale
        val drawHeight = bitmap.height * imageScale
        offsetX = (width - drawWidth) / 2f
        offsetY = (height - drawHeight) / 2f
        imageDest.set(offsetX, offsetY, offsetX + drawWidth, offsetY + drawHeight)
    }

    private fun chooseDragTarget(x: Float, y: Float): DragTarget {
        computeImageDestination()
        val rect = imageRectToView(selectionRect)
        val threshold = 44f
        val centerViewX = imageToViewX(centerX)
        return when {
            abs(x - centerViewX) <= threshold && y >= rect.top - threshold && y <= rect.bottom + threshold -> DragTarget.CENTER
            abs(x - rect.left) <= threshold -> DragTarget.LEFT
            abs(x - rect.right) <= threshold -> DragTarget.RIGHT
            abs(y - rect.top) <= threshold -> DragTarget.TOP
            abs(y - rect.bottom) <= threshold -> DragTarget.BOTTOM
            rect.contains(x, y) -> DragTarget.MOVE
            else -> DragTarget.NONE
        }
    }

    private fun updateSelection(viewX: Float, viewY: Float) {
        if (dragTarget == DragTarget.NONE) return
        val imageX = viewToImageX(viewX)
        val imageY = viewToImageY(viewY)
        val minWidth = bitmap.width * 0.08f
        val minHeight = bitmap.height * 0.08f

        when (dragTarget) {
            DragTarget.LEFT -> selectionRect.left = imageX.coerceIn(0f, selectionRect.right - minWidth)
            DragTarget.RIGHT -> selectionRect.right = imageX.coerceIn(selectionRect.left + minWidth, bitmap.width.toFloat())
            DragTarget.TOP -> selectionRect.top = imageY.coerceIn(0f, selectionRect.bottom - minHeight)
            DragTarget.BOTTOM -> selectionRect.bottom = imageY.coerceIn(selectionRect.top + minHeight, bitmap.height.toFloat())
            DragTarget.CENTER -> centerX = imageX.coerceIn(selectionRect.left, selectionRect.right)
            DragTarget.MOVE -> {
                val halfWidth = selectionRect.width() / 2f
                val halfHeight = selectionRect.height() / 2f
                val newLeft = (imageX - halfWidth).coerceIn(0f, bitmap.width - selectionRect.width())
                val newTop = (imageY - halfHeight).coerceIn(0f, bitmap.height - selectionRect.height())
                val centerOffset = centerX - selectionRect.left
                selectionRect.offsetTo(newLeft, newTop)
                centerX = (selectionRect.left + centerOffset).coerceIn(selectionRect.left, selectionRect.right)
            }
            DragTarget.NONE -> Unit
        }
        centerX = centerX.coerceIn(selectionRect.left, selectionRect.right)
        onSelectionChanged?.invoke(selection)
    }

    private fun imageRectToView(rect: RectF): RectF =
        RectF(imageToViewX(rect.left), imageToViewY(rect.top), imageToViewX(rect.right), imageToViewY(rect.bottom))

    private fun imageToViewX(x: Float): Float = offsetX + x * imageScale
    private fun imageToViewY(y: Float): Float = offsetY + y * imageScale
    private fun viewToImageX(x: Float): Float = ((x - offsetX) / imageScale).coerceIn(0f, bitmap.width.toFloat())
    private fun viewToImageY(y: Float): Float = ((y - offsetY) / imageScale).coerceIn(0f, bitmap.height.toFloat())

    private fun drawOutsideShade(canvas: Canvas, rect: RectF) {
        canvas.drawRect(imageDest.left, imageDest.top, imageDest.right, rect.top, shadePaint)
        canvas.drawRect(imageDest.left, rect.bottom, imageDest.right, imageDest.bottom, shadePaint)
        canvas.drawRect(imageDest.left, rect.top, rect.left, rect.bottom, shadePaint)
        canvas.drawRect(rect.right, rect.top, imageDest.right, rect.bottom, shadePaint)
    }

    private fun drawHandles(canvas: Canvas, rect: RectF, centerViewX: Float) {
        val radius = 10f
        canvas.drawCircle(rect.left, rect.centerY(), radius, handlePaint)
        canvas.drawCircle(rect.right, rect.centerY(), radius, handlePaint)
        canvas.drawCircle(rect.centerX(), rect.top, radius, handlePaint)
        canvas.drawCircle(rect.centerX(), rect.bottom, radius, handlePaint)
        canvas.drawCircle(centerViewX, rect.centerY(), radius + 2f, handlePaint)
    }

    private enum class DragTarget {
        NONE,
        LEFT,
        RIGHT,
        TOP,
        BOTTOM,
        CENTER,
        MOVE,
    }
}
