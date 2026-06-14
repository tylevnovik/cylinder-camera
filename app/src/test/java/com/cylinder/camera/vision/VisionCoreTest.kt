package com.cylinder.camera.vision

import com.cylinder.camera.vision.core.CylinderUnwrapCore
import com.cylinder.camera.vision.core.CylinderProjectionEstimator
import com.cylinder.camera.vision.core.ImageQualityCore
import com.cylinder.camera.vision.core.PerspectiveCore
import com.cylinder.camera.vision.core.PixelImage
import com.cylinder.camera.vision.core.StripCore
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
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
    fun cylindricalUnwrapMapsOutputColumnsToCylinderAngles() {
        val source = PixelImage(
            width = 5,
            height = 3,
            pixels = intArrayOf(
                gray(0), gray(10), gray(20), gray(30), gray(40),
                gray(1), gray(11), gray(21), gray(31), gray(41),
                gray(2), gray(12), gray(22), gray(32), gray(42),
            ),
        )

        val output = CylinderUnwrapCore.unwrap(
            source = source,
            centerX = 2f,
            radius = 1f,
            topY = 0f,
            bottomY = 2f,
            thetaStart = 0f,
            thetaEnd = 0f,
            outputWidth = 1,
            outputHeight = 3,
        )

        assertEquals(20, output[0, 0].red())
        assertEquals(21, output[0, 1].red())
        assertEquals(22, output[0, 2].red())
    }

    @Test
    fun cylinderProjectionEstimatorUsesMostOfTheVisibleCylinderArc() {
        val estimate = CylinderProjectionEstimator.estimate(
            centerX = 50f,
            leftX = 0f,
            rightX = 100f,
            topY = 20f,
            bottomY = 220f,
        )

        assertTrue(estimate.thetaEnd - estimate.thetaStart > 2.4f)
        assertTrue(estimate.outputWidth > 100)
        assertTrue(estimate.outputHeight >= 200)
    }

    @Test
    fun cylinderProjectionEstimatorCanReachVisibleHalfCylinderEdges() {
        val estimate = CylinderProjectionEstimator.estimate(
            centerX = 50f,
            leftX = 0f,
            rightX = 100f,
            topY = 20f,
            bottomY = 220f,
            sideCoverage = 1f,
        )

        assertTrue(abs((estimate.thetaEnd - estimate.thetaStart) - Math.PI.toFloat()) < 0.001f)
        assertTrue(estimate.outputWidth >= 155)
    }

    @Test
    fun cylindricalUnwrapKeepsCenterColumnInsideSelectedVerticalBounds() {
        val source = PixelImage(
            width = 3,
            height = 5,
            pixels = IntArray(15) { index ->
                val y = index / 3
                gray(y * 50)
            },
        )

        val output = CylinderUnwrapCore.unwrap(
            source = source,
            centerX = 1f,
            radius = 1f,
            topY = 1f,
            bottomY = 3f,
            thetaStart = (-Math.PI / 2).toFloat(),
            thetaEnd = (Math.PI / 2).toFloat(),
            outputWidth = 3,
            outputHeight = 3,
            verticalPerspective = 0.5f,
        )

        assertEquals(50, output[1, 0].red())
        assertEquals(150, output[1, 2].red())
        assertTrue(output[0, 0].red() > output[1, 0].red())
        assertTrue(output[0, 2].red() < output[1, 2].red())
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

    private fun gray(value: Int): Int {
        val clamped = value.coerceIn(0, 255)
        return (255 shl 24) or (clamped shl 16) or (clamped shl 8) or clamped
    }

    private fun Int.red(): Int = (this shr 16) and 0xFF
}
