package com.cylinder.camera.vision

import com.cylinder.camera.vision.core.ArcEstimator
import com.cylinder.camera.vision.core.ArcStripCore
import com.cylinder.camera.vision.core.ArcUnwrapCore
import com.cylinder.camera.vision.core.CylinderEdgeDetector
import com.cylinder.camera.vision.core.CylinderGeometry
import com.cylinder.camera.vision.core.ImageQualityCore
import com.cylinder.camera.vision.core.PanoramaBuilder
import com.cylinder.camera.vision.core.PerspectiveCore
import com.cylinder.camera.vision.core.PixelImage
import com.cylinder.camera.vision.core.Pt
import com.cylinder.camera.vision.core.QuadCorners
import com.cylinder.camera.vision.core.StripAlignerCore
import com.cylinder.camera.vision.core.StripCore
import kotlin.math.PI
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class VisionCoreTest {
    @Test
    fun bilinearSampleAveragesNeighborPixels() {
        val image = PixelImage(
            width = 2,
            height = 2,
            pixels = intArrayOf(
                gray(0), gray(100),
                gray(200), gray(255),
            ),
        )

        val sampled = image.bilinearSample(0.5f, 0.5f)

        assertTrue(abs(sampled.red() - 139) <= 1)
    }

    @Test
    fun arcUnwrapCenterColumnMapsToCylinderAxis() {
        // Source: horizontal gray ramp. Column index 0..4 maps to gray 0..40.
        val source = PixelImage(
            width = 5,
            height = 3,
            pixels = intArrayOf(
                gray(0), gray(10), gray(20), gray(30), gray(40),
                gray(1), gray(11), gray(21), gray(31), gray(41),
                gray(2), gray(12), gray(22), gray(32), gray(42),
            ),
        )

        // Axis at x=2, arc spanning [-theta, +theta]. Center column (u=0.5)
        // should map to theta=0 -> sourceX = centerX = 2 -> gray 20/21/22.
        val corners = QuadCorners(
            tl = Pt(1f, 0f),
            tr = Pt(3f, 0f),
            bl = Pt(1f, 2f),
            br = Pt(3f, 2f),
        )
        val output = ArcUnwrapCore.unwrap(
            source = source,
            centerX = 2f,
            radius = 1f,
            thetaStart = -0.5f,
            thetaEnd = 0.5f,
            corners = corners,
            outputWidth = 3,
            outputHeight = 3,
        )

        // Center output column samples the axis column (x=2).
        assertEquals(20, output[1, 0].red())
        assertEquals(21, output[1, 1].red())
        assertEquals(22, output[1, 2].red())
    }

    @Test
    fun arcUnwrapSamplesCornersIndependently() {
        // Vertical ramp: each row y has gray y*50. Width is irrelevant here.
        val source = PixelImage(
            width = 5,
            height = 5,
            pixels = IntArray(25) { index -> gray((index / 5) * 50) },
        )

        // Left edge spans y=[1,3] (TL.y=1, BL.y=3); right edge spans y=[2,4]
        // (TR.y=2, BR.y=4). The two edges have DIFFERENT vertical ranges, so
        // at the same output row the left and right columns must sample
        // different source rows -- proving corners are independent.
        val corners = QuadCorners(
            tl = Pt(0f, 1f),
            tr = Pt(4f, 2f),
            bl = Pt(0f, 3f),
            br = Pt(4f, 4f),
        )
        val output = ArcUnwrapCore.unwrap(
            source = source,
            centerX = 2f,
            radius = 1f,
            thetaStart = -0.5f,
            thetaEnd = 0.5f,
            corners = corners,
            outputWidth = 3,
            outputHeight = 3,
        )

        // Top row (v=0): left col samples y=1 -> gray 50; right col samples
        // y=2 -> gray 100. Left and right differ because corners differ.
        assertEquals(50, output[0, 0].red())
        assertEquals(100, output[2, 0].red())
        // Bottom row (v=1): left y=3 -> 150; right y=4 -> 200.
        assertEquals(150, output[0, 2].red())
        assertEquals(200, output[2, 2].red())
    }

    @Test
    fun arcUnwrapTreatsLeftAndRightEdgesSymmetrically() {
        // Source symmetric around x=5: column 0 and 4 match, 1 and 3 match.
        val source = PixelImage(
            width = 5,
            height = 1,
            pixels = intArrayOf(
                gray(0), gray(10), gray(20), gray(10), gray(0),
            ),
        )

        val corners = QuadCorners(
            tl = Pt(0f, 0f),
            tr = Pt(4f, 0f),
            bl = Pt(0f, 0f),
            br = Pt(4f, 0f),
        )
        val output = ArcUnwrapCore.unwrap(
            source = source,
            centerX = 2f,
            radius = 1f,
            thetaStart = (-PI / 4).toFloat(),
            thetaEnd = (PI / 4).toFloat(),
            corners = corners,
            outputWidth = 9,
            outputHeight = 1,
        )

        // The output must be left-right symmetric: column i == column 8-i.
        for (i in 0..3) {
            assertEquals(
                output[i, 0].red(),
                output[8 - i, 0].red(),
                "expected symmetric columns $i and ${8 - i}",
            )
        }
    }

    @Test
    fun arcEstimatorDerivesRadiusFromCornerSpan() {
        // Corners span x=[10, 50], so halfWidth=20. With thetaSpan=PI/2,
        // halfSpan=PI/4, sin(PI/4)=0.707, radius = 20/0.707 ~ 28.3.
        val corners = QuadCorners(
            tl = Pt(10f, 100f),
            tr = Pt(50f, 100f),
            bl = Pt(10f, 200f),
            br = Pt(50f, 200f),
        )
        val estimate = ArcEstimator.estimate(
            corners = corners,
            thetaSpan = (PI / 2).toFloat(),
        )

        assertEquals(30f, estimate.centerX, 0.01f)
        // halfWidth=20, sin(PI/4)~0.7071 -> radius ~ 28.28
        assertTrue(abs(estimate.radius - 28.28f) < 0.5f)
        assertTrue(abs((estimate.thetaEnd - estimate.thetaStart) - (PI / 2).toFloat()) < 0.001f)
        // outputWidth = radius * thetaSpan ~ 28.28 * 1.5708 ~ 44.4 -> 44.
        assertTrue(estimate.outputWidth >= 40)
        assertTrue(estimate.outputHeight >= 90)
    }

    @Test
    fun arcEstimatorScalesRadiusWithThetaSpan() {
        // Same corner span (halfWidth fixed), wider thetaSpan -> smaller
        // radius: radius = halfWidth / sin(thetaSpan/2), and sin() grows with
        // the angle, so a wider visible arc means a tighter circle.
        val corners = QuadCorners(
            tl = Pt(10f, 0f),
            tr = Pt(50f, 0f),
            bl = Pt(10f, 100f),
            br = Pt(50f, 100f),
        )
        val narrow = ArcEstimator.estimate(corners, thetaSpan = (PI / 4).toFloat())
        val wide = ArcEstimator.estimate(corners, thetaSpan = (PI / 2).toFloat())

        assertTrue(wide.radius < narrow.radius)
    }

    @Test
    fun perspectiveCorrectionKeepsAxisAlignedRectangleStable() {
        val source = PixelImage(
            width = 3,
            height = 3,
            pixels = intArrayOf(
                gray(0), gray(10), gray(20),
                gray(30), gray(40), gray(50),
                gray(60), gray(70), gray(80),
            ),
        )

        val corrected = PerspectiveCore.correct(
            source = source,
            points = listOf(
                0f to 0f,
                2f to 0f,
                2f to 2f,
                0f to 2f,
            ),
            outputWidth = 3,
            outputHeight = 3,
        )

        assertEquals(0, corrected[0, 0].red())
        assertEquals(40, corrected[1, 1].red())
        assertEquals(80, corrected[2, 2].red())
    }

    @Test
    fun qualityAnalyzerRatesSharpEdgesHigherThanFlatImage() {
        val flat = PixelImage.solid(4, 4, gray(128))
        val checker = PixelImage(
            width = 4,
            height = 4,
            pixels = IntArray(16) { index ->
                val x = index % 4
                val y = index / 4
                if ((x + y) % 2 == 0) gray(0) else gray(255)
            },
        )

        assertTrue(ImageQualityCore.calculateSharpness(checker) > ImageQualityCore.calculateSharpness(flat))
    }

    @Test
    fun exposureScorePrefersBalancedBrightness() {
        val dark = PixelImage.solid(4, 4, gray(0))
        val balanced = PixelImage.solid(4, 4, gray(128))
        val bright = PixelImage.solid(4, 4, gray(255))

        val balancedScore = ImageQualityCore.calculateExposureScore(balanced)

        assertTrue(balancedScore > ImageQualityCore.calculateExposureScore(dark))
        assertTrue(balancedScore > ImageQualityCore.calculateExposureScore(bright))
    }

    @Test
    fun stripExtractionUsesCenterBandAndRequestedVerticalBounds() {
        val source = PixelImage(
            width = 10,
            height = 4,
            pixels = IntArray(40) { index -> gray(index % 10) },
        )

        val strip = StripCore.extractCenterStrip(
            source = source,
            topY = 1,
            bottomY = 3,
            widthRatio = 0.2f,
        )

        assertEquals(2, strip.width)
        assertEquals(2, strip.height)
        assertEquals(4, strip[0, 0].red())
        assertEquals(5, strip[1, 1].red())
    }

    @Test
    fun stripStitchingOverlapsWithFeatherBlend() {
        val left = PixelImage.solid(3, 2, gray(0))
        val right = PixelImage.solid(3, 2, gray(100))

        val stitched = StripCore.stitch(listOf(left, right), overlapRatio = 1f / 3f)

        assertEquals(5, stitched.width)
        assertEquals(2, stitched.height)
        assertEquals(0, stitched[0, 0].red())
        assertTrue(abs(stitched[2, 0].red() - 50) <= 1)
        assertEquals(100, stitched[4, 1].red())
    }

    @Test
    fun arcStripHasTrueArcLengthWidth() {
        // radius=10, half-window=0.5 rad -> full span=1.0 rad -> arc width=10.
        val source = PixelImage.solid(20, 10, gray(128))
        val strip = ArcStripCore.extract(
            source = source,
            centerX = 10f,
            radius = 10f,
            topY = 0f,
            bottomY = 10f,
            thetaHalfWindow = 0.5f,
        )
        assertEquals(10, strip.width)
        assertEquals(10, strip.height)
    }

    @Test
    fun arcStripSamplesCylinderAxisAtCenterColumn() {
        // Horizontal ramp: column x has gray x*10. Axis at x=5.
        val source = PixelImage(
            width = 11,
            height = 1,
            pixels = IntArray(11) { gray(it * 10) },
        )
        val strip = ArcStripCore.extract(
            source = source,
            centerX = 5f,
            radius = 5f,
            topY = 0f,
            bottomY = 1f,
            thetaHalfWindow = 0.5f,
        )
        // Center column maps to theta=0 -> sourceX=centerX=5 -> gray 50.
        val center = strip.width / 2
        assertEquals(50, strip[center, 0].red())
    }

    @Test
    fun arcStripIsLeftRightSymmetricForSymmetricSource() {
        val source = PixelImage(
            width = 9,
            height = 1,
            pixels = intArrayOf(
                gray(0), gray(10), gray(20), gray(30), gray(40),
                gray(30), gray(20), gray(10), gray(0),
            ),
        )
        val strip = ArcStripCore.extract(
            source = source,
            centerX = 4f,
            radius = 4f,
            topY = 0f,
            bottomY = 1f,
            thetaHalfWindow = (PI / 4).toFloat(),
        )
        for (i in 0 until strip.width / 2) {
            assertEquals(
                strip[i, 0].red(),
                strip[strip.width - 1 - i, 0].red(),
                "expected symmetric columns $i and ${strip.width - 1 - i}",
            )
        }
    }

    @Test
    fun nccAlignerRecoversKnownHorizontalOffset() {
        // Build a strip with a distinctive pattern, then a second strip that is
        // the same pattern shifted right by 4 px (simulating rotation forward).
        val pattern = IntArray(20) { gray((it * 17) % 256) }
        val prev = PixelImage(20, 1, pattern)
        val shifted = IntArray(20) { index ->
            // curr[i] corresponds to prev[i + 4]; fill tail with constant.
            if (index + 4 < 20) pattern[index + 4] else gray(200)
        }
        val curr = PixelImage(20, 1, shifted)

        val result = StripAlignerCore.align(prev, curr, searchRangeX = 10)

        assertEquals(4, result.offsetPx)
        assertTrue(result.confidence > 0.8f, "confidence=${result.confidence}")
    }

    @Test
    fun nccAlignerReturnsZeroConfidenceForIdenticalConstantStrips() {
        // Constant strips have zero variance -> NCC undefined -> confidence 0,
        // offset 0. Prevents division-by-zero and spurious high-confidence matches.
        val prev = PixelImage.solid(10, 2, gray(128))
        val curr = PixelImage.solid(10, 2, gray(128))

        val result = StripAlignerCore.align(prev, curr, searchRangeX = 5)

        assertEquals(0, result.offsetPx)
        assertTrue(result.confidence <= 0.001f)
    }

    @Test
    fun nccAlignerHandlesMultiRowStrips() {
        // Two-row strip, shifted by 3. Verifies the sum runs over all rows.
        val base = IntArray(15) { gray((it * 31) % 256) }
        val prevPixels = IntArray(30) { index ->
            base[index % 15]
        }
        val prev = PixelImage(15, 2, prevPixels)
        val shifted = IntArray(30) { index ->
            val col = index % 15
            if (col + 3 < 15) base[col + 3] else gray(50)
        }
        val curr = PixelImage(15, 2, shifted)

        val result = StripAlignerCore.align(prev, curr, searchRangeX = 8)

        assertEquals(3, result.offsetPx)
    }

    @Test
    fun stitchWithOffsetsPlacesSecondStripAtMeasuredOffset() {
        // prev width 6, curr width 6, offset 2 -> overlap 4, output width 6+2=8.
        val prev = PixelImage(6, 1, IntArray(6) { gray(0) })
        val curr = PixelImage(6, 1, IntArray(6) { gray(100) })

        val stitched = StripCore.stitchWithOffsets(listOf(prev, curr), offsetsX = listOf(2))

        assertEquals(8, stitched.width)
        assertEquals(1, stitched.height)
        // Left of overlap is pure prev.
        assertEquals(0, stitched[0, 0].red())
        // Right of overlap is pure curr.
        assertEquals(100, stitched[7, 0].red())
    }

    @Test
    fun stitchWithOffsetsFeathersOverlapRegion() {
        val prev = PixelImage(4, 1, IntArray(4) { gray(0) })
        val curr = PixelImage(4, 1, IntArray(4) { gray(100) })
        // offset 2 -> overlap [2,4), 2 px wide. Midpoint of overlap ~ 50.
        val stitched = StripCore.stitchWithOffsets(listOf(prev, curr), offsetsX = listOf(2))

        assertEquals(6, stitched.width)
        // Overlap columns 2,3 should blend toward 100.
        assertTrue(stitched[2, 0].red() < 50, "col2=${stitched[2, 0].red()}")
        assertTrue(stitched[3, 0].red() > 50, "col3=${stitched[3, 0].red()}")
    }

    @Test
    fun stitchWithOffsetsHandlesThreeStrips() {
        val a = PixelImage(5, 1, IntArray(5) { gray(10) })
        val b = PixelImage(5, 1, IntArray(5) { gray(20) })
        val c = PixelImage(5, 1, IntArray(5) { gray(30) })
        // offsets: b at +3, c at +3 relative to b -> c left edge at 6.
        val stitched = StripCore.stitchWithOffsets(listOf(a, b, c), offsetsX = listOf(3, 3))

        assertEquals(11, stitched.width)
        assertEquals(10, stitched[0, 0].red())
        assertEquals(30, stitched[10, 0].red())
    }

    @Test
    fun panoramaBuilderOrchestratesIdenticalFrames() {
        // Two identical solid frames: NCC has zero variance, so the measured
        // offset is treated as an outlier and replaced with the robust median
        // step. The panorama width therefore equals a single strip width plus
        // that fallback step.
        val frame = PixelImage.solid(40, 4, gray(128))
        val geometry = CylinderGeometry(centerX = 20f, radius = 20f, topY = 0f, bottomY = 4f)

        val result = PanoramaBuilder.build(
            frames = listOf(frame, frame),
            geometry = geometry,
            thetaHalfWindow = 0.25f,
            searchRange = 8,
        )

        val stripWidth = (20f * 0.5f).toInt() // radius * 2 * halfWindow = 10
        assertEquals(4, result.panorama.height)
        assertEquals(1, result.offsetsX.size)
        // Identical frames produce no measurable offset; outlier rejection
        // substitutes the fallback step of 30 px.
        assertTrue(result.offsetsX.first() > 0, "offset=${result.offsetsX.first()}")
        assertTrue(result.panorama.width >= stripWidth, "width=${result.panorama.width}")
        assertFalse(result.isClosed)
    }

    @Test
    fun panoramaBuilderDoesNotCloseForPartialCoverage() {
        val frame = PixelImage.solid(30, 4, gray(128))
        val geometry = CylinderGeometry(centerX = 15f, radius = 15f, topY = 0f, bottomY = 4f)

        val result = PanoramaBuilder.build(
            frames = listOf(frame, frame),
            geometry = geometry,
            thetaHalfWindow = 0.2f,
            searchRange = 5,
        )

        // Two identical frames -> offset 0 -> accumulated angle 0 -> not closed.
        assertFalse(result.isClosed)
    }

    @Test
    fun panoramaBuilderClosesAndTrimsWhenSingleFrameCoversFullCircle() {
        // halfWindow = PI -> full span 2PI -> one frame covers the full circle.
        val source = PixelImage.solid(200, 4, gray(100))
        val geometry = CylinderGeometry(centerX = 100f, radius = 50f, topY = 0f, bottomY = 4f)

        val result = PanoramaBuilder.build(
            frames = listOf(source),
            geometry = geometry,
            thetaHalfWindow = PI.toFloat(),
            searchRange = 0,
        )

        assertTrue(result.isClosed)
        // Trimmed width = 2pi * radius ~ 314.
        val expected = (2 * PI * 50f).toInt()
        assertTrue(
            abs(result.panorama.width - expected) <= 2,
            "expected ~$expected got ${result.panorama.width}",
        )
    }

    @Test
    fun cylinderEdgeDetectorFindsCylinderBounds() {
        // Image: dark background (gray 30), bright cylinder band in columns 40-120.
        val w = 200
        val h = 100
        val pixels = IntArray(w * h) { index ->
            val x = index % w
            if (x in 40..120) gray(200) else gray(30)
        }
        val source = PixelImage(w, h, pixels)
        val geometry = CylinderEdgeDetector.detect(source)
        assertNotNull(geometry, "detector should find edges")
        // Edges should be near 40 and 120 (within a few px due to smoothing).
        assertTrue(geometry.centerX in 75f..85f, "centerX=${geometry.centerX}")
        assertTrue(geometry.radius in 35f..45f, "radius=${geometry.radius}")
    }

    @Test
    fun cylinderEdgeDetectorReturnsNullForUniformImage() {
        val source = PixelImage.solid(100, 100, gray(128))
        val geometry = CylinderEdgeDetector.detect(source)
        assertNull(geometry, "uniform image has no edges")
    }

    private fun gray(value: Int): Int {
        val clamped = value.coerceIn(0, 255)
        return (255 shl 24) or (clamped shl 16) or (clamped shl 8) or clamped
    }

    private fun Int.red(): Int = (this shr 16) and 0xFF
}
