package com.cylinder.camera.vision.detection

import android.graphics.Bitmap
import android.graphics.PointF
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max

/**
 * Auto-detects the four corners of a cylindrical label in a photo, so the user
 * doesn't have to place them by hand.
 *
 * Pipeline: downscale -> grayscale -> Canny edges -> largest external contour
 * -> polygonal approximation (approxPolyDP). If the approximation yields four
 * vertices, they are ordered TL/TR/BR/BL and returned; otherwise the label
 * boundary is considered un-detectable and [detect] returns null, letting the
 * caller fall back to a default rectangle.
 *
 * Reflections, transparent labels, or busy backgrounds can defeat the contour
 * fit, which is why the result is always treated as a suggestion the user can
 * correct in the editor.
 */
object LabelDetector {
    private const val WORK_SIDE = 800
    private const val MIN_CONTOUR_AREA_RATIO = 0.05
    private const val POLY_EPSILON_RATIO = 0.02

    init {
        // Static init: the org.opencv:opencv AAR bundles native libs, so no
        // OpenCV Manager app is required.
        OpenCVLoader.initLocal()
    }

    /**
     * @return four corners in source-image coordinates ordered TL, TR, BR, BL,
     *         or null if no quadrilateral could be fit.
     */
    fun detect(source: Bitmap): List<PointF>? {
        val work = downscaleForDetection(source)
        val scale = source.width.toFloat() / work.width.toFloat()
        var gray: Mat? = null
        var edges: Mat? = null
        try {
            gray = grayMat(work) ?: return null
            // Blur reduces specular-noise edges, then Canny finds boundaries.
            Imgproc.blur(gray, gray, Size(3.0, 3.0))
            edges = Mat()
            Imgproc.Canny(gray, edges, 50.0, 150.0)

            val quad = findLargestQuadContour(edges, gray.cols(), gray.rows()) ?: return null
            // Map back to source-image coordinates.
            return quad.map { PointF((it.x * scale).toFloat(), (it.y * scale).toFloat()) }
        } finally {
            gray?.release()
            edges?.release()
            work.recycle()
        }
    }

    private fun downscaleForDetection(source: Bitmap): Bitmap {
        val longest = max(source.width, source.height)
        if (longest <= WORK_SIDE) return Bitmap.createBitmap(source)
        val s = WORK_SIDE.toFloat() / longest
        return Bitmap.createScaledBitmap(
            source,
            (source.width * s).toInt().coerceAtLeast(1),
            (source.height * s).toInt().coerceAtLeast(1),
            true,
        )
    }

    private fun grayMat(bitmap: Bitmap): Mat? {
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        val rgba = Mat(bitmap.height, bitmap.width, CvType.CV_8UC4)
        rgba.put(0, 0, intsToBytes(pixels))
        val gray = Mat()
        Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
        rgba.release()
        return gray
    }

    private fun intsToBytes(ints: IntArray): ByteArray {
        val bytes = ByteArray(ints.size * 4)
        var i = 0
        for (value in ints) {
            bytes[i++] = (value and 0xFF).toByte()
            bytes[i++] = (value shr 8 and 0xFF).toByte()
            bytes[i++] = (value shr 16 and 0xFF).toByte()
            bytes[i++] = (value ushr 24 and 0xFF).toByte()
        }
        return bytes
    }

    private fun findLargestQuadContour(edges: Mat, width: Int, height: Int): List<Point>? {
        val contours = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        try {
            Imgproc.findContours(edges, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            val minArea = width * height * MIN_CONTOUR_AREA_RATIO

            // Sort by area descending; pick the first one that reduces to 4 pts.
            val sorted = contours.sortedByDescending { Imgproc.contourArea(it) }
            for (contour in sorted) {
                if (Imgproc.contourArea(contour) < minArea) break
                val approx = approxQuad(contour) ?: continue
                return approx
            }
            return null
        } finally {
            contours.forEach { it.release() }
            hierarchy.release()
        }
    }

    private fun approxQuad(contour: MatOfPoint): List<Point>? {
        val contour2f = MatOfPoint2f(*contour.toArray())
        val approx2f = MatOfPoint2f()
        try {
            val perimeter = Imgproc.arcLength(contour2f, true)
            val epsilon = perimeter * POLY_EPSILON_RATIO
            Imgproc.approxPolyDP(contour2f, approx2f, epsilon, true)
            val points = approx2f.toList()
            if (points.size != 4) return null
            return orderCorners(points)
        } finally {
            contour2f.release()
            approx2f.release()
        }
    }

    /**
     * Order the four detected vertices as TL, TR, BR, BL by computing the
     * convex hull and rotating it so the topmost-leftmost point is first.
     */
    private fun orderCorners(points: List<Point>): List<Point> {
        // Sum and difference of coordinates identify corners regardless of
        // orientation: min sum = TL, max sum = BR, min diff = BL, max diff = TR.
        val bySum = points.sortedBy { it.x + it.y }
        val byDiff = points.sortedBy { it.y - it.x }
        val tl = bySum.first()
        val br = bySum.last()
        val bl = byDiff.first()
        val tr = byDiff.last()
        return listOf(tl, tr, br, bl)
    }
}
