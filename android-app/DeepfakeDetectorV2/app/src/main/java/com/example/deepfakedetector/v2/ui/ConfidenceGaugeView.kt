package com.example.deepfakedetector.v2.ui

import android.animation.ArgbEvaluator
import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import android.view.animation.DecelerateInterpolator

/** Animated 270° ring gauge with a big number in the middle and a small caption under it. */
class ConfidenceGaugeView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private val density = resources.displayMetrics.density
    private val stroke = 12f * density

    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = stroke; strokeCap = Paint.Cap.ROUND
        color = Color.parseColor("#223047")
    }
    private val arcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = stroke; strokeCap = Paint.Cap.ROUND
        color = Color.parseColor("#4F8CFF")
    }
    private val valuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#F2F6FC"); textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }
    private val captionPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#8A96AB"); textAlign = Paint.Align.CENTER
        textSize = 11f * density; letterSpacing = 0.08f
    }

    private val rect = RectF()
    private var fraction = 0f
    private var valueText = "—"
    private var caption = "WAITING"
    private var animator: ValueAnimator? = null

    /** [value] 0..1 fills the ring; [text] is shown in the centre. */
    fun show(value: Float, color: Int, text: String, captionText: String, animate: Boolean = true) {
        valueText = text
        caption = captionText.uppercase()
        animator?.cancel()
        val target = value.coerceIn(0f, 1f)
        if (!animate) {
            fraction = target; arcPaint.color = color; invalidate(); return
        }
        val startFraction = fraction
        val startColor = arcPaint.color
        val evaluator = ArgbEvaluator()
        animator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 650
            interpolator = DecelerateInterpolator()
            addUpdateListener {
                val t = it.animatedValue as Float
                fraction = startFraction + (target - startFraction) * t
                arcPaint.color = evaluator.evaluate(t, startColor, color) as Int
                invalidate()
            }
            start()
        }
    }

    fun reset() {
        animator?.cancel()
        fraction = 0f; valueText = "—"; caption = "WAITING"
        arcPaint.color = Color.parseColor("#4F8CFF")
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val size = minOf(width, height).toFloat()
        val left = (width - size) / 2f + stroke / 2f
        val top = (height - size) / 2f + stroke / 2f
        rect.set(left, top, left + size - stroke, top + size - stroke)
        canvas.drawArc(rect, 135f, 270f, false, trackPaint)
        if (fraction > 0f) canvas.drawArc(rect, 135f, 270f * fraction, false, arcPaint)

        valuePaint.textSize = size * 0.24f
        val cx = width / 2f
        val cy = height / 2f
        canvas.drawText(valueText, cx, cy + valuePaint.textSize * 0.30f, valuePaint)
        canvas.drawText(caption, cx, cy + valuePaint.textSize * 0.30f + captionPaint.textSize * 1.9f, captionPaint)
    }

    override fun onDetachedFromWindow() {
        animator?.cancel()
        super.onDetachedFromWindow()
    }
}
