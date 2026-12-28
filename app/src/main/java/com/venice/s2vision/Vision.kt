package com.venice.s2vision

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

object Vision {

    data class Box(val l: Float, val t: Float, val r: Float, val b: Float) {
        val cx: Float get() = (l + r) / 2f
        val cy: Float get() = (t + b) / 2f
        val area: Float get() = (r - l) * (b - t)
    }

    // Широкие пороги по умолчанию: ловят красный, оранжевый, розовый
    private const val DEFAULT_H_MIN = 0
    private const val DEFAULT_H_MAX = 180
    private const val DEFAULT_S_MIN = 50
    private const val DEFAULT_V_MIN = 40

    private val rgba = Mat()
    private val hsv = Mat()
    private val mask = Mat()
    private val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))

    @Synchronized
    fun detect(
        bmp: Bitmap,
        minArea: Double = 800.0,
        hMin: Int = DEFAULT_H_MIN,
        hMax: Int = DEFAULT_H_MAX,
        sMin: Int = DEFAULT_S_MIN,
        vMin: Int = DEFAULT_V_MIN
    ): List<Box> {
        Utils.bitmapToMat(bmp, rgba)
        Imgproc.cvtColor(rgba, hsv, Imgproc.COLOR_RGB2HSV)

        val mask1 = Mat()
        val mask2 = Mat()
        Core.inRange(
            hsv,
            Scalar(hMin.toDouble(), sMin.toDouble(), vMin.toDouble()),
            Scalar(15.0, 255.0, 255.0),
            mask1
        )
        Core.inRange(
            hsv,
            Scalar(165.0, sMin.toDouble(), vMin.toDouble()),
            Scalar(180.0, 255.0, 255.0),
            mask2
        )
        Core.add(mask1, mask2, mask)
        mask1.release()
        mask2.release()

        Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_CLOSE, kernel)
        Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN, kernel)

        val contours = ArrayList<MatOfPoint>()
        Imgproc.findContours(mask, contours, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

        val out = ArrayList<Box>()
        for (c in contours) {
            val r = Imgproc.boundingRect(c)
            if (r.area() >= minArea) {
                out.add(Box(r.x.toFloat(), r.y.toFloat(), (r.x + r.width).toFloat(), (r.y + r.height).toFloat()))
            }
            c.release()
        }
        return out
    }
}
