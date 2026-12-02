package com.example.deepfakedetector.v2.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.net.Uri
import org.json.JSONObject
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.FaceDetectorYN
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Settings exported by notebook 06 (app_preprocessing.json). Every number the app uses for
 * preprocessing and decisions comes from this file, so the phone reproduces the notebook.
 */
data class EngineConfig(
    val modelFile: String,
    val detectorFile: String,
    val inputSize: Int,
    val temperature: Double,
    val threshold: Double,
    val frames: Int,
    val minValidFaces: Int,
    val boxScale: Double,
    val scoreThreshold: Float,
    val nmsThreshold: Float,
    val minFacePx: Double,
    val sourceRun: String,
    val sourceTestAuc: Double,
    /** Score on a dataset the model never saw in training (FF++ model only). */
    val crossDataset: String?,
    val crossDatasetAuc: Double
) {
    /** Human-readable training set, derived from the run that was exported. */
    val trainedOnLabel: String
        get() = when {
            sourceRun.contains("celeb_sbi") -> "Celeb-DF v2 strict split + self-blended fakes"
            sourceRun.contains("runs_strict") -> "Celeb-DF v2 · strict identity-purged split"
            sourceRun.contains("celebdf") -> "Celeb-DF v2 · standard split"
            sourceRun.contains("ffpp") -> "FaceForensics++"
            else -> sourceRun
        }

    companion object {
        fun fromJson(text: String): EngineConfig {
            val j = JSONObject(text)
            val det = j.getJSONObject("face_detector")
            val sampling = j.getJSONObject("sampling")
            return EngineConfig(
                modelFile = j.getJSONObject("model_files").getString("onnx"),
                detectorFile = det.optString("file", "face_detection_yunet_2023mar.onnx"),
                inputSize = j.getJSONObject("input").getJSONArray("shape").getInt(1),
                temperature = j.getJSONObject("calibration").getDouble("temperature"),
                threshold = j.getJSONObject("decision").getDouble("threshold"),
                frames = sampling.getInt("frames"),
                minValidFaces = sampling.getInt("min_valid_faces"),
                boxScale = j.optDouble("box_scale", 1.3),
                scoreThreshold = det.optDouble("score_threshold", 0.6).toFloat(),
                nmsThreshold = det.optDouble("nms_threshold", 0.3).toFloat(),
                minFacePx = det.optDouble("min_face_px", 40.0),
                sourceRun = j.optString("source_run", ""),
                sourceTestAuc = j.optDouble("source_test_auc", Double.NaN),
                crossDataset = j.optJSONObject("cross_dataset")?.optString("dataset"),
                crossDatasetAuc = j.optJSONObject("cross_dataset")?.optDouble("video_auc", Double.NaN) ?: Double.NaN
            )
        }
    }
}

/**
 * The two detectors shipped with the app. Each lives in its own assets folder with the model and
 * the app_preprocessing.json exported for it; the face detector is shared.
 */
enum class ModelProfile(val assetDir: String) {
    /** Trained and tested on Celeb-DF v2 (strict identity-purged split). Default. */
    SPECIALIST("celebdf"),
    /** Trained on FaceForensics++, tested on Celeb-DF without retraining (cross-dataset). */
    GENERALIST("ffpp")
}

/** One sampled frame. [probability] is null when no usable face was found in it. */
data class FrameResult(
    val sampleIndex: Int,
    val timeMs: Long,
    val thumbnail: Bitmap?,
    val logit: Double?,
    val probability: Double?
)

enum class Verdict { REAL, FAKE, NO_FACE }

/** Input problems that make a verdict less trustworthy (thresholds from notebook 09's robustness tests). */
enum class InputWarning { DARK, SMALL_FACE, SEVERAL_FACES, FEW_FACES }

data class VideoResult(
    val verdict: Verdict,
    /** Calibrated probability that the video is fake: sigmoid(mean logit / T). */
    val fakeProbability: Double,
    /** 50% at the decision threshold, 100% at the far end of the scale (see [decisionConfidence]). */
    val confidence: Double,
    val facesUsed: Int,
    val framesSampled: Int,
    /** How many face frames lean the same way as the final verdict. */
    val agreeingFrames: Int,
    val threshold: Double,
    val elapsedMs: Long,
    /** Mean raw logit over face frames (before temperature): the number compared in the self-test. */
    val meanLogit: Double = Double.NaN,
    val warnings: List<InputWarning> = emptyList(),
    /** Median face height in source pixels and median crop brightness (0–255), for the warning texts. */
    val medianFacePx: Double = Double.NaN,
    val medianBrightness: Double = Double.NaN
)

/** What one analysed face frame measured. */
private class FaceScore(
    val logit: Double,
    val thumbnail: Bitmap,
    val facePx: Double,
    val brightness: Double,
    val otherLargeFaces: Int
)

interface AnalysisListener {
    fun onStart(totalFrames: Int, frameTimesMs: LongArray)
    fun onFrame(frame: FrameResult, runningProbability: Double?)
    fun onFinished(result: VideoResult)
}

/**
 * The v3 detection pipeline, step for step the same as training (Library C / predict_video_v3.py):
 * 16 frames evenly spread over 2–98% of the clip → YuNet face + 5 landmarks → eyes-level rotation →
 * square crop 1.3 × face size → 256 × 256 RGB 0..255 → MobileNetV3 logit per frame →
 * mean of logits → temperature → locked threshold.
 *
 * Frames are read by exact frame index, so the same video always gives the same frames,
 * the same crops and therefore the same answer.
 */
class DeepfakeEngine(context: Context, val profile: ModelProfile) : Closeable {

    val config: EngineConfig
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val detector: FaceDetectorYN
    private val inputBuffer: FloatBuffer
    private val pixelBytes: ByteArray

    init {
        check(OpenCVLoader.initLocal()) { "OpenCV failed to load" }
        val app = context.applicationContext
        config = EngineConfig.fromJson(
            app.assets.open("${profile.assetDir}/app_preprocessing.json").bufferedReader().use { it.readText() }
        )
        val modelBytes = app.assets.open("${profile.assetDir}/${config.modelFile}").use { it.readBytes() }
        val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
        session = env.createSession(modelBytes, options)
        inputName = session.inputNames.first()

        val detectorPath = copyAsset(app, config.detectorFile).absolutePath
        detector = FaceDetectorYN.create(
            detectorPath, "", Size(320.0, 320.0),
            config.scoreThreshold, config.nmsThreshold, 5000
        )

        val n = config.inputSize * config.inputSize * 3
        inputBuffer = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        pixelBytes = ByteArray(n)
    }

    /** Runs on a background thread. Callbacks arrive on the same thread. */
    fun analyze(context: Context, uri: Uri, isCancelled: () -> Boolean, listener: AnalysisListener) {
        val started = System.currentTimeMillis()
        FrameReader(context, uri).use { reader ->
            val plan = reader.samplePlan(config.frames)
            listener.onStart(plan.size, LongArray(plan.size) { plan[it].timeMs })

            val scores = ArrayList<FaceScore>()
            for ((i, target) in plan.withIndex()) {
                if (isCancelled()) return
                val bitmap = reader.frame(target)
                val face = if (bitmap != null) scoreFrame(bitmap) else null
                bitmap?.recycle()

                val probability = face?.let { sigmoid(it.logit / config.temperature) }
                if (face != null) scores.add(face)
                val running = if (scores.isEmpty()) null
                else sigmoid(scores.map { it.logit }.average() / config.temperature)
                listener.onFrame(
                    FrameResult(i, target.timeMs, face?.thumbnail, face?.logit, probability),
                    running
                )
            }
            if (isCancelled()) return
            listener.onFinished(decide(scores, plan.size, System.currentTimeMillis() - started))
        }
    }

    private fun decide(scores: List<FaceScore>, sampled: Int, elapsedMs: Long): VideoResult {
        val thr = config.threshold
        val logits = scores.map { it.logit }
        val facePx = median(scores.map { it.facePx })
        val brightness = median(scores.map { it.brightness })
        val warnings = ArrayList<InputWarning>()
        if (scores.isNotEmpty()) {
            if (brightness < DARK_BRIGHTNESS) warnings.add(InputWarning.DARK)
            if (facePx < SMALL_FACE_PX) warnings.add(InputWarning.SMALL_FACE)
            if (scores.count { it.otherLargeFaces > 0 } >= SEVERAL_FACES_SHARE * scores.size) {
                warnings.add(InputWarning.SEVERAL_FACES)
            }
        }
        if (scores.size >= config.minValidFaces && scores.size < FEW_FACES_SHARE * sampled) {
            warnings.add(InputWarning.FEW_FACES)
        }
        if (logits.size < config.minValidFaces) {
            return VideoResult(Verdict.NO_FACE, Double.NaN, 0.0, logits.size, sampled, 0, thr, elapsedMs,
                Double.NaN, warnings, facePx, brightness)
        }
        val mean = logits.average()
        val p = sigmoid(mean / config.temperature)
        val fake = p >= thr
        val agreeing = logits.count { (sigmoid(it / config.temperature) >= thr) == fake }
        return VideoResult(
            verdict = if (fake) Verdict.FAKE else Verdict.REAL,
            fakeProbability = p,
            confidence = decisionConfidence(p, thr),
            facesUsed = logits.size,
            framesSampled = sampled,
            agreeingFrames = agreeing,
            threshold = thr,
            elapsedMs = elapsedMs,
            meanLogit = mean,
            warnings = warnings,
            medianFacePx = facePx,
            medianBrightness = brightness
        )
    }

    /** Blocking analysis for the self-test (no UI updates). */
    fun analyzeBlocking(context: Context, uri: Uri, isCancelled: () -> Boolean): VideoResult? {
        var out: VideoResult? = null
        analyze(context, uri, isCancelled, object : AnalysisListener {
            override fun onStart(totalFrames: Int, frameTimesMs: LongArray) {}
            override fun onFrame(frame: FrameResult, runningProbability: Double?) { frame.thumbnail?.recycle() }
            override fun onFinished(result: VideoResult) { out = result }
        })
        return out
    }

    /** Detect, align, crop and score one frame. Returns null if there is no usable face. */
    private fun scoreFrame(bitmap: Bitmap): FaceScore? {
        val rgba = Mat()
        val bgr = Mat()
        val small = Mat()
        val faces = Mat()
        val crop = Mat()
        val rgb = Mat()
        val thumb = Mat()
        try {
            val src = if (bitmap.config == Bitmap.Config.ARGB_8888) bitmap
            else bitmap.copy(Bitmap.Config.ARGB_8888, false)
            Utils.bitmapToMat(src, rgba)
            if (src !== bitmap) src.recycle()
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)

            // Detect on a copy whose longest side is at most 960 px (speed), map boxes back to full size.
            val longest = max(bgr.cols(), bgr.rows())
            val scale = if (longest > MAX_DETECT_SIDE) MAX_DETECT_SIDE.toDouble() / longest else 1.0
            val detectMat = if (scale < 1.0) {
                Imgproc.resize(bgr, small, Size(), scale, scale, Imgproc.INTER_AREA); small
            } else bgr
            detector.setInputSize(Size(detectMat.cols().toDouble(), detectMat.rows().toDouble()))
            detector.detect(detectMat, faces)
            if (faces.rows() <= 0) return null

            // Largest face (w × h), as in training.
            var best: FloatArray? = null
            var bestArea = -1f
            val areas = ArrayList<Float>()
            for (r in 0 until faces.rows()) {
                val row = FloatArray(faces.cols())
                faces.get(r, 0, row)
                if (row.size < 14) continue
                val area = row[2] * row[3]
                areas.add(area)
                if (area > bestArea) { bestArea = area; best = row }
            }
            val f = best ?: return null
            // Another face at least a quarter the size of the main one counts as "several faces".
            val otherLarge: Int = areas.count { it < bestArea && it >= OTHER_FACE_AREA * bestArea } +
                (areas.count { it == bestArea } - 1).coerceAtLeast(0)
            for (k in 0 until 14) f[k] = (f[k] / scale).toFloat()
            if (minOf(f[2], f[3]) < config.minFacePx) return null

            alignCrop(bgr, f, crop)
            val mean = MatOfDouble()
            val std = MatOfDouble()
            Core.meanStdDev(crop, mean, std)
            val spread = std.toArray().average()
            val m: DoubleArray = mean.toArray()   // BGR channel means of the aligned face crop
            val brightness: Double = 0.114 * m[0] + 0.587 * m[1] + 0.299 * m[2]
            mean.release(); std.release()
            if (spread < 2.0) return null   // blank / frozen frame

            Imgproc.cvtColor(crop, rgb, Imgproc.COLOR_BGR2RGB)
            val logit = runModel(rgb)

            Imgproc.resize(rgb, thumb, Size(THUMB_PX.toDouble(), THUMB_PX.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            val thumbBitmap = Bitmap.createBitmap(THUMB_PX, THUMB_PX, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(thumb, thumbBitmap)
            return FaceScore(logit, thumbBitmap, minOf(f[2], f[3]).toDouble(), brightness, otherLarge)
        } finally {
            rgba.release(); bgr.release(); small.release(); faces.release()
            crop.release(); rgb.release(); thumb.release()
        }
    }

    /** Identical to align_crop() used in training: level the eyes, square box 1.3 × face, 256 px. */
    private fun alignCrop(frameBgr: Mat, f: FloatArray, out: Mat) {
        val x = f[0].toDouble(); val y = f[1].toDouble(); val w = f[2].toDouble(); val h = f[3].toDouble()
        // YuNet landmarks: [4,5] right eye, [6,7] left eye. Sort the two by x, as training does.
        val e1 = Point(f[4].toDouble(), f[5].toDouble())
        val e2 = Point(f[6].toDouble(), f[7].toDouble())
        val (a, b) = if (e1.x <= e2.x) e1 to e2 else e2 to e1
        val roll = Math.toDegrees(atan2(b.y - a.y, b.x - a.x)).coerceIn(-MAX_ROLL, MAX_ROLL)
        val cx = x + w / 2.0
        val cy = y + h / 2.0
        val size = config.inputSize.toDouble()
        val side = config.boxScale * max(w, h)
        val m = Imgproc.getRotationMatrix2D(Point(cx, cy), roll, size / side)
        m.put(0, 2, m.get(0, 2)[0] + size / 2.0 - cx)
        m.put(1, 2, m.get(1, 2)[0] + size / 2.0 - cy)
        Imgproc.warpAffine(
            frameBgr, out, m, Size(size, size),
            Imgproc.INTER_LINEAR, Core.BORDER_REFLECT_101
        )
        m.release()
    }

    /** NHWC float32 RGB 0..255; normalisation happens inside the exported model. */
    private fun runModel(rgb: Mat): Double {
        rgb.get(0, 0, pixelBytes)
        inputBuffer.rewind()
        for (v in pixelBytes) inputBuffer.put((v.toInt() and 0xFF).toFloat())
        inputBuffer.rewind()
        val s = config.inputSize.toLong()
        val logit: Double = OnnxTensor.createTensor(env, inputBuffer, longArrayOf(1, s, s, 3)).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { out ->
                when (val v = out[0].value) {
                    is Array<*> -> (v[0] as FloatArray)[0].toDouble()
                    is FloatArray -> v[0].toDouble()
                    else -> error("Unexpected model output")
                }
            }
        }
        return logit
    }

    override fun close() {
        session.close()
    }

    companion object {
        private const val MAX_DETECT_SIDE = 960
        /** Under-exposed test video changed 11% of verdicts in notebook 09 (gamma 1.8 ≈ face brightness < 70). */
        const val DARK_BRIGHTNESS = 70.0
        /** Faces were ≥ 40 px in training; below ~80 px detail is mostly upsampled. */
        const val SMALL_FACE_PX = 80.0
        private const val OTHER_FACE_AREA = 0.25f
        private const val SEVERAL_FACES_SHARE = 0.3
        private const val FEW_FACES_SHARE = 0.75

        fun median(v: List<Double>): Double {
            if (v.isEmpty()) return Double.NaN
            val s = v.sorted()
            return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2.0
        }
        private const val MAX_ROLL = 30.0
        private const val THUMB_PX = 112

        fun sigmoid(x: Double): Double = 1.0 / (1.0 + exp(-x.coerceIn(-60.0, 60.0)))

        /**
         * Confidence in the verdict, on a scale where the decision threshold is 50%:
         * a fake probability far above the threshold → close to 100% confident "fake";
         * far below → close to 100% confident "real".
         */
        fun decisionConfidence(p: Double, thr: Double): Double =
            if (p >= thr) 0.5 + 0.5 * (p - thr) / (1.0 - thr)
            else 0.5 + 0.5 * (thr - p) / thr

        private fun copyAsset(context: Context, name: String): File {
            val out = File(context.filesDir, name)
            context.assets.open(name).use { input ->
                FileOutputStream(out, false).use { input.copyTo(it) }
            }
            return out
        }
    }
}

/** A frame to read: exact index when the container reports a frame count, else a timestamp. */
data class FrameTarget(val index: Int, val timeMs: Long)

/** Frame-exact, deterministic reader. */
private class FrameReader(context: Context, uri: Uri) : Closeable {
    private val retriever = MediaMetadataRetriever().apply { setDataSource(context, uri) }
    private val durationMs =
        retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
    private val frameCount =
        retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toIntOrNull() ?: 0
    private val rotation =
        retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
    private val rawWidth =
        retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
    private val rawHeight =
        retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0

    init {
        if (durationMs <= 0L && frameCount <= 0) throw IllegalStateException("Could not read this video.")
    }

    /** n positions spread uniformly from 2% to 98% of the clip, like training. */
    fun samplePlan(n: Int): List<FrameTarget> {
        val positions = (0 until n).map { if (n == 1) 0.5 else 0.02 + 0.96 * it / (n - 1) }
        return if (frameCount > 0) {
            positions.map { (it * (frameCount - 1)).roundToInt() }
                .distinct()
                .map { FrameTarget(it, if (frameCount > 0) it * durationMs / frameCount else 0L) }
        } else {
            positions.map { FrameTarget(-1, (it * durationMs).toLong()) }
        }
    }

    fun frame(t: FrameTarget): Bitmap? {
        val raw = (if (t.index >= 0) runCatching { retriever.getFrameAtIndex(t.index) }.getOrNull() else null)
            ?: retriever.getFrameAtTime(t.timeMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
            ?: return null
        return uprightFrame(raw)
    }

    /** Some decoders return the frame before the 90°/270° rotation of phone videos: fix those. */
    private fun uprightFrame(b: Bitmap): Bitmap {
        val r = ((rotation % 360) + 360) % 360
        if ((r != 90 && r != 270) || rawWidth <= 0 || rawHeight <= 0) return b
        val stillUnrotated = b.width == rawWidth && b.height == rawHeight && abs(rawWidth - rawHeight) > 0
        if (!stillUnrotated) return b
        val m = Matrix().apply { postRotate(r.toFloat()) }
        val rotated = Bitmap.createBitmap(b, 0, 0, b.width, b.height, m, true)
        if (rotated !== b) b.recycle()
        return rotated
    }

    override fun close() {
        runCatching { retriever.release() }
    }
}
