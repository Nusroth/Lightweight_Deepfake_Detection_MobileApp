package com.example.deepfakedetector.v2.ui

import android.animation.ArgbEvaluator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View

/**
 * One bar per sampled frame: its height is that frame's fake probability.
 * Green below the decision threshold, amber near it, red above it. Frames without a face show as
 * an empty outline. Tapping a bar reports its index (used to seek the video there).
 */
class FrameScoreChartView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var onBarClick: ((Int) -> Unit)? = null

    private val density = resources.displayMetrics.density
    private var values: Array<Float?> = emptyArray()
    private var filled = BooleanArray(0)
    private var threshold = 0.5f
    private var highlighted = -1

    private val evaluator = ArgbEvaluator()
    private val green = Color.parseColor("#22C55E")
    private val amber = Color.parseColor("#F59E0B")
    private val red = Color.parseColor("#F43F5E")

    private val barPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val emptyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 1.5f * density; color = Color.parseColor("#2A3850")
    }
    private val pendingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#172033") }
    private val thresholdPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 1.5f * density; color = Color.parseColor("#8A96AB")
        pathEffect = DashPathEffect(floatArrayOf(6f * density, 5f * density), 0f)
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#8A96AB"); textSize = 10f * density
    }
    private val highlightPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 2f * density; color = Color.parseColor("#F2F6FC")
    }
    private val rect = RectF()

    fun reset(count: Int, decisionThreshold: Float) {
        values = arrayOfNulls(count)
        filled = BooleanArray(count)
        threshold = decisionThreshold
        highlighted = -1
        invalidate()
    }

    /** [probability] null = this frame was read but had no usable face. */
    fun setValue(index: Int, probability: Float?) {
        if (index !in values.indices) return
        values[index] = probability
        filled[index] = true
        invalidate()
    }

    fun highlight(index: Int) {
        highlighted = index
        invalidate()
    }

    private fun colorFor(p: Float): Int = if (p < threshold) {
        evaluator.evaluate((p / threshold).coerceIn(0f, 1f), green, amber) as Int
    } else {
        evaluator.evaluate(((p - threshold) / (1f - threshold)).coerceIn(0f, 1f), amber, red) as Int
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val n = values.size
        if (n == 0) return
        val top = 14f * density
        val bottom = height.toFloat() - 2f * density
        val chartH = bottom - top
        val slot = width.toFloat() / n
        val gap = slot * 0.22f
        val radius = 4f * density

        for (i in 0 until n) {
            val l = i * slot + gap / 2f
            val r = (i + 1) * slot - gap / 2f
            val v = values[i]
            when {
                !filled[i] -> {
                    rect.set(l, bottom - chartH * 0.12f, r, bottom); canvas.drawRoundRect(rect, radius, radius, pendingPaint)
                }
                v == null -> {
                    rect.set(l, bottom - chartH * 0.12f, r, bottom); canvas.drawRoundRect(rect, radius, radius, emptyPaint)
                }
                else -> {
                    val h = maxOf(chartH * v, 4f * density)
                    barPaint.color = colorFor(v)
                    rect.set(l, bottom - h, r, bottom); canvas.drawRoundRect(rect, radius, radius, barPaint)
                    if (i == highlighted) canvas.drawRoundRect(rect, radius, radius, highlightPaint)
                }
            }
        }
        val ty = bottom - chartH * threshold
        canvas.drawLine(0f, ty, width.toFloat(), ty, thresholdPaint)
        canvas.drawText("threshold ${(threshold * 100).toInt()}%", 2f * density, ty - 4f * density, labelPaint)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (values.isEmpty()) return false
        if (event.action == MotionEvent.ACTION_UP) {
            val index = (event.x / (width.toFloat() / values.size)).toInt().coerceIn(0, values.size - 1)
            if (filled[index] && values[index] != null) {
                highlight(index)
                onBarClick?.invoke(index)
            }
            performClick()
        }
        return true
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }
}
