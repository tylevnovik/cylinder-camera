package com.cylinder.camera.vision.core

import kotlin.math.abs

object PerspectiveCore {
    fun correct(
        source: PixelImage,
        points: List<Pair<Float, Float>>,
        outputWidth: Int,
        outputHeight: Int,
    ): PixelImage {
        require(points.size == 4) { "points must contain top-left, top-right, bottom-right, bottom-left" }
        require(outputWidth > 0) { "outputWidth must be positive" }
        require(outputHeight > 0) { "outputHeight must be positive" }

        val destinationPoints = listOf(
            0f to 0f,
            (outputWidth - 1).toFloat() to 0f,
            (outputWidth - 1).toFloat() to (outputHeight - 1).toFloat(),
            0f to (outputHeight - 1).toFloat(),
        )
        val homography = solveHomography(destinationPoints, points)
        val output = PixelImage.empty(outputWidth, outputHeight)

        for (y in 0 until outputHeight) {
            for (x in 0 until outputWidth) {
                val mapped = homography?.map(x.toFloat(), y.toFloat())
                    ?: bilinearQuad(points, x.toFloat(), y.toFloat(), outputWidth, outputHeight)
                output[x, y] = source.bilinearSample(mapped.first, mapped.second)
            }
        }

        return output
    }

    private fun bilinearQuad(
        points: List<Pair<Float, Float>>,
        x: Float,
        y: Float,
        outputWidth: Int,
        outputHeight: Int,
    ): Pair<Float, Float> {
        val u = if (outputWidth == 1) 0f else x / (outputWidth - 1)
        val v = if (outputHeight == 1) 0f else y / (outputHeight - 1)
        val topX = points[0].first + (points[1].first - points[0].first) * u
        val topY = points[0].second + (points[1].second - points[0].second) * u
        val bottomX = points[3].first + (points[2].first - points[3].first) * u
        val bottomY = points[3].second + (points[2].second - points[3].second) * u
        return (topX + (bottomX - topX) * v) to (topY + (bottomY - topY) * v)
    }

    private fun solveHomography(
        from: List<Pair<Float, Float>>,
        to: List<Pair<Float, Float>>,
    ): Homography? {
        val matrix = Array(8) { DoubleArray(9) }
        for (i in 0 until 4) {
            val sourceX = from[i].first.toDouble()
            val sourceY = from[i].second.toDouble()
            val targetX = to[i].first.toDouble()
            val targetY = to[i].second.toDouble()

            val rowX = i * 2
            matrix[rowX][0] = sourceX
            matrix[rowX][1] = sourceY
            matrix[rowX][2] = 1.0
            matrix[rowX][6] = -targetX * sourceX
            matrix[rowX][7] = -targetX * sourceY
            matrix[rowX][8] = targetX

            val rowY = rowX + 1
            matrix[rowY][3] = sourceX
            matrix[rowY][4] = sourceY
            matrix[rowY][5] = 1.0
            matrix[rowY][6] = -targetY * sourceX
            matrix[rowY][7] = -targetY * sourceY
            matrix[rowY][8] = targetY
        }

        val solution = gaussianElimination(matrix) ?: return null
        return Homography(solution)
    }

    private fun gaussianElimination(matrix: Array<DoubleArray>): DoubleArray? {
        val size = 8
        for (column in 0 until size) {
            var pivot = column
            for (row in column + 1 until size) {
                if (abs(matrix[row][column]) > abs(matrix[pivot][column])) {
                    pivot = row
                }
            }
            if (abs(matrix[pivot][column]) < 1e-9) return null
            if (pivot != column) {
                val temp = matrix[column]
                matrix[column] = matrix[pivot]
                matrix[pivot] = temp
            }

            val pivotValue = matrix[column][column]
            for (col in column until size + 1) {
                matrix[column][col] /= pivotValue
            }
            for (row in 0 until size) {
                if (row == column) continue
                val factor = matrix[row][column]
                for (col in column until size + 1) {
                    matrix[row][col] -= factor * matrix[column][col]
                }
            }
        }

        return DoubleArray(size) { row -> matrix[row][size] }
    }

    private class Homography(private val h: DoubleArray) {
        fun map(x: Float, y: Float): Pair<Float, Float> {
            val xd = x.toDouble()
            val yd = y.toDouble()
            val denominator = h[6] * xd + h[7] * yd + 1.0
            if (abs(denominator) < 1e-9) return 0f to 0f
            val mappedX = (h[0] * xd + h[1] * yd + h[2]) / denominator
            val mappedY = (h[3] * xd + h[4] * yd + h[5]) / denominator
            return mappedX.toFloat() to mappedY.toFloat()
        }
    }
}
