package com.cylinder.camera.vision.core

/**
 * A 2D point in source-image space. Kept Android-free so the core unwrap
 * pipeline remains unit-testable on the JVM.
 */
data class Pt(val x: Float, val y: Float)

/**
 * Four independent corner points defining the visible arc segment of a
 * cylindrical label, in source-image coordinates.
 *
 * Order matches the perspective pipeline: top-left, top-right,
 * bottom-right, bottom-left (clockwise).
 *
 * Unlike the previous axis-aligned rectangle + centerX model, every corner
 * is free: the left/right edges can sit at different x per row (perspective)
 * and the top/bottom edges can tilt. This is what lets the arc unwrap treat
 * both sides symmetrically.
 */
data class QuadCorners(
    val tl: Pt,
    val tr: Pt,
    val bl: Pt,
    val br: Pt,
) {
    /** Center of the top edge (TL-TR midpoint). */
    val topCenter: Pt
        get() = Pt((tl.x + tr.x) / 2f, (tl.y + tr.y) / 2f)

    /** Center of the bottom edge (BL-BR midpoint). */
    val bottomCenter: Pt
        get() = Pt((bl.x + br.x) / 2f, (bl.y + br.y) / 2f)

    /**
     * Left/right edge x positions and the resulting half-width at a given
     * normalized row v in [0, 1] (0 = top edge, 1 = bottom edge). Edges are
     * interpolated linearly between the matching top/bottom corners, which
     * captures horizontal perspective convergence.
     */
    fun horizontalBounds(v: Float): HorizontalBounds {
        val xLeft = tl.x + (bl.x - tl.x) * v
        val xRight = tr.x + (br.x - tr.x) * v
        return HorizontalBounds(
            xLeft = xLeft,
            xRight = xRight,
            centerX = (xLeft + xRight) / 2f,
            halfWidth = (xRight - xLeft) / 2f,
        )
    }

    /**
     * Vertical (y) position of the top and bottom edges at a given normalized
     * arc column u in [0, 1] (0 = left end of arc, 1 = right end). Linear
     * interpolation between the matching corners captures vertical perspective.
     */
    fun verticalBounds(u: Float): VerticalBounds {
        val yTop = tl.y + (tr.y - tl.y) * u
        val yBottom = bl.y + (br.y - bl.y) * u
        return VerticalBounds(yTop = yTop, yBottom = yBottom)
    }
}

data class HorizontalBounds(
    val xLeft: Float,
    val xRight: Float,
    val centerX: Float,
    val halfWidth: Float,
)

data class VerticalBounds(
    val yTop: Float,
    val yBottom: Float,
)
