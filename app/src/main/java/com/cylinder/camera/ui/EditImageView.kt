package com.cylinder.camera.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import com.cylinder.camera.vision.core.Pt
import com.cylinder.camera.vision.core.QuadCorners
import kotlin.math.abs

/**
 * Four independent corner points defining the cylindrical label selection in
 * source-image coordinates, in clockwise order: top-left, top-right,
 * bottom-right, bottom-left.
 *
 * Replaces the previous (rect, centerX) model. Every corner is free: the top
 * and bottom edges can tilt and the left/right edges can converge, which is
 * what the arc unwrap needs to treat both sides symmetrically.
 */
data class EditSelection(
    val tl: PointF,
    val tr: PointF,
    val bl: PointF,
    val br: PointF,
)

/** Convert to the Android-free core quad type used by the unwrap pipeline. */
fun EditSelection.toQuad(): QuadCorners = QuadCorners(
    tl = Pt(tl.x, tl.y),
    tr = Pt(tr.x, tr.y),
    bl = Pt(bl.x, bl.y),
    br = Pt(br.x, br.y),
)

/** Scale all four corners by [scale] (used when downscaling for processing). */
fun EditSelection.scaled(scale: Float): EditSelection = EditSelection(
    tl = PointF(tl.x * scale, tl.y * scale),
    tr = PointF(tr.x * scale, tr.y * scale),
    bl = PointF(bl.x * scale, bl.y * scale),
    br = PointF(br.x * scale, br.y * scale),
)

class EditImageView(
    context: Context,
    private val bitmap: Bitmap,
) : View(context) {
    private val imageDest = RectF()
    private var imageScale = 1f
    private var offsetX = 0f
    private var offsetY = 0f

    private var selection = defaultSelection()
    private var dragTarget = DragTarget.NONE
    var onSelectionChanged: ((EditSelection) -> Unit)? = null

    private val imagePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val shadePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(120, 0, 0, 0) }
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        strokeWidth = 4f
        style = Paint.Style.STROKE
    }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(62, 166, 255)
        style = Paint.Style.FILL
    }

    val currentSelection: EditSelection
        get() = selection

    /**
     * Replace the selection (e.g. from auto-detection). Coordinates are in
     * image-pixel space.
     */
    fun setSelection(selection: EditSelection) {
        this.selection = clampSelection(selection)
        invalidate()
        onSelectionChanged?.invoke(this.selection)
    }

    private fun defaultSelection(): EditSelection {
        val left = bitmap.width * 0.18f
        val right = bitmap.width * 0.82f
        val top = bitmap.height * 0.25f
        val bottom = bitmap.height * 0.75f
        return EditSelection(
            tl = PointF(left, top),
            tr = PointF(right, top),
            bl = PointF(left, bottom),
            br = PointF(right, bottom),
        )
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        computeImageDestination()
        canvas.drawColor(Color.rgb(16, 20, 24))
        canvas.drawBitmap(bitmap, null, imageDest, imagePaint)

        val v = selectionToView(selection)
        drawOutsideShade(canvas, v)
        // Selection quad: tl -> tr -> br -> bl -> tl
        val path = android.graphics.Path().apply {
            moveTo(v.tl.x, v.tl.y)
            lineTo(v.tr.x, v.tr.y)
            lineTo(v.br.x, v.br.y)
            lineTo(v.bl.x, v.bl.y)
            close()
        }
        canvas.drawPath(path, linePaint)
        drawHandles(canvas, v)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.actionMasked == MotionEvent.ACTION_DOWN) {
            parent?.requestDisallowInterceptTouchEvent(true)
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
            parent?.requestDisallowInterceptTouchEvent(false)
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
        val v = selectionToView(selection)
        val threshold = 48f
        // Corners first (highest priority), then edges, then interior move.
        return when {
            dist(x, y, v.tl) <= threshold -> DragTarget.TL
            dist(x, y, v.tr) <= threshold -> DragTarget.TR
            dist(x, y, v.br) <= threshold -> DragTarget.BR
            dist(x, y, v.bl) <= threshold -> DragTarget.BL
            nearEdge(x, y, v.tl, v.tr, threshold) -> DragTarget.TOP
            nearEdge(x, y, v.bl, v.br, threshold) -> DragTarget.BOTTOM
            nearEdge(x, y, v.tl, v.bl, threshold) -> DragTarget.LEFT
            nearEdge(x, y, v.tr, v.br, threshold) -> DragTarget.RIGHT
            insideQuad(x, y, v) -> DragTarget.MOVE
            else -> DragTarget.NONE
        }
    }

    private fun updateSelection(viewX: Float, viewY: Float) {
        if (dragTarget == DragTarget.NONE) return
        val imageX = viewToImageX(viewX)
        val imageY = viewToImageY(viewY)
        val w = bitmap.width.toFloat()
        val h = bitmap.height.toFloat()
        val s = selection

        val updated = when (dragTarget) {
            DragTarget.TL -> s.copy(tl = PointF(imageX.coerceIn(0f, w), imageY.coerceIn(0f, h)))
            DragTarget.TR -> s.copy(tr = PointF(imageX.coerceIn(0f, w), imageY.coerceIn(0f, h)))
            DragTarget.BR -> s.copy(br = PointF(imageX.coerceIn(0f, w), imageY.coerceIn(0f, h)))
            DragTarget.BL -> s.copy(bl = PointF(imageX.coerceIn(0f, w), imageY.coerceIn(0f, h)))
            DragTarget.TOP -> {
                val newY = imageY.coerceIn(0f, h)
                s.copy(tl = PointF(s.tl.x, newY), tr = PointF(s.tr.x, newY))
            }
            DragTarget.BOTTOM -> {
                val newY = imageY.coerceIn(0f, h)
                s.copy(bl = PointF(s.bl.x, newY), br = PointF(s.br.x, newY))
            }
            DragTarget.LEFT -> {
                val newX = imageX.coerceIn(0f, w)
                s.copy(tl = PointF(newX, s.tl.y), bl = PointF(newX, s.bl.y))
            }
            DragTarget.RIGHT -> {
                val newX = imageX.coerceIn(0f, w)
                s.copy(tr = PointF(newX, s.tr.y), br = PointF(newX, s.br.y))
            }
            DragTarget.MOVE -> {
                val cx = (s.tl.x + s.tr.x + s.bl.x + s.br.x) / 4f
                val cy = (s.tl.y + s.tr.y + s.bl.y + s.br.y) / 4f
                val dx = (imageX - cx).coerceIn(-cx, w - cx)
                val dy = (imageY - cy).coerceIn(-cy, h - cy)
                EditSelection(
                    tl = PointF(s.tl.x + dx, s.tl.y + dy),
                    tr = PointF(s.tr.x + dx, s.tr.y + dy),
                    bl = PointF(s.bl.x + dx, s.bl.y + dy),
                    br = PointF(s.br.x + dx, s.br.y + dy),
                )
            }
            DragTarget.NONE -> s
        }
        selection = clampSelection(updated)
        onSelectionChanged?.invoke(selection)
    }

    private fun clampSelection(s: EditSelection): EditSelection {
        val w = bitmap.width.toFloat()
        val h = bitmap.height.toFloat()
        return EditSelection(
            tl = PointF(s.tl.x.coerceIn(0f, w), s.tl.y.coerceIn(0f, h)),
            tr = PointF(s.tr.x.coerceIn(0f, w), s.tr.y.coerceIn(0f, h)),
            bl = PointF(s.bl.x.coerceIn(0f, w), s.bl.y.coerceIn(0f, h)),
            br = PointF(s.br.x.coerceIn(0f, w), s.br.y.coerceIn(0f, h)),
        )
    }

    private fun selectionToView(s: EditSelection) = EditSelection(
        tl = PointF(imageToViewX(s.tl.x), imageToViewY(s.tl.y)),
        tr = PointF(imageToViewX(s.tr.x), imageToViewY(s.tr.y)),
        bl = PointF(imageToViewX(s.bl.x), imageToViewY(s.bl.y)),
        br = PointF(imageToViewX(s.br.x), imageToViewY(s.br.y)),
    )

    private fun imageToViewX(x: Float): Float = offsetX + x * imageScale
    private fun imageToViewY(y: Float): Float = offsetY + y * imageScale
    private fun viewToImageX(x: Float): Float = ((x - offsetX) / imageScale).coerceIn(0f, bitmap.width.toFloat())
    private fun viewToImageY(y: Float): Float = ((y - offsetY) / imageScale).coerceIn(0f, bitmap.height.toFloat())

    private fun drawOutsideShade(canvas: Canvas, v: EditSelection) {
        val path = android.graphics.Path().apply {
            fillType = android.graphics.Path.FillType.EVEN_ODD
            moveTo(imageDest.left, imageDest.top)
            lineTo(imageDest.right, imageDest.top)
            lineTo(imageDest.right, imageDest.bottom)
            lineTo(imageDest.left, imageDest.bottom)
            close()
            moveTo(v.tl.x, v.tl.y)
            lineTo(v.tr.x, v.tr.y)
            lineTo(v.br.x, v.br.y)
            lineTo(v.bl.x, v.bl.y)
            close()
        }
        canvas.drawPath(path, shadePaint)
    }

    private fun drawHandles(canvas: Canvas, v: EditSelection) {
        val radius = 12f
        canvas.drawCircle(v.tl.x, v.tl.y, radius, handlePaint)
        canvas.drawCircle(v.tr.x, v.tr.y, radius, handlePaint)
        canvas.drawCircle(v.br.x, v.br.y, radius, handlePaint)
        canvas.drawCircle(v.bl.x, v.bl.y, radius, handlePaint)
    }

    private fun dist(x: Float, y: Float, p: PointF): Float = abs(x - p.x) + abs(y - p.y)

    private fun nearEdge(x: Float, y: Float, a: PointF, b: PointF, threshold: Float): Boolean {
        // Distance from point to segment a-b.
        val dx = b.x - a.x
        val dy = b.y - a.y
        val len2 = dx * dx + dy * dy
        if (len2 < 1f) return dist(x, y, a) <= threshold
        var t = ((x - a.x) * dx + (y - a.y) * dy) / len2
        t = t.coerceIn(0f, 1f)
        val px = a.x + t * dx
        val py = a.y + t * dy
        return abs(x - px) <= threshold && abs(y - py) <= threshold
    }

    private fun insideQuad(x: Float, y: Float, v: EditSelection): Boolean {
        // Point-in-polygon via cross-product sign test for the convex quad.
        val pts = listOf(v.tl, v.tr, v.br, v.bl)
        var hasPos = false
        var hasNeg = false
        for (i in pts.indices) {
            val a = pts[i]
            val b = pts[(i + 1) % pts.size]
            val cross = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x)
            if (cross > 0) hasPos = true else if (cross < 0) hasNeg = true
        }
        return !(hasPos && hasNeg)
    }

    private enum class DragTarget {
        NONE, TL, TR, BR, BL, TOP, BOTTOM, LEFT, RIGHT, MOVE
    }
}
