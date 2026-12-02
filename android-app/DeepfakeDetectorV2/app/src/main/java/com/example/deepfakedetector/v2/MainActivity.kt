package com.example.deepfakedetector.v2

import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import android.graphics.Typeface
import android.view.View
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import com.example.deepfakedetector.v2.engine.AnalysisListener
import com.example.deepfakedetector.v2.engine.DeepfakeEngine
import com.example.deepfakedetector.v2.engine.FrameResult
import com.example.deepfakedetector.v2.engine.InputWarning
import com.example.deepfakedetector.v2.engine.ModelProfile
import com.example.deepfakedetector.v2.engine.Verdict
import com.example.deepfakedetector.v2.engine.VideoResult
import com.example.deepfakedetector.v2.ui.ConfidenceGaugeView
import com.example.deepfakedetector.v2.ui.FrameScoreChartView
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.progressindicator.LinearProgressIndicator
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

class MainActivity : AppCompatActivity() {

    // ---- views
    private lateinit var playerView: PlayerView
    private lateinit var emptyState: View
    private lateinit var scanBadge: TextView
    private lateinit var modelChip: TextView
    private lateinit var videoName: TextView
    private lateinit var pickButton: MaterialButton
    private lateinit var reanalyzeButton: MaterialButton
    private lateinit var gauge: ConfidenceGaugeView
    private lateinit var verdictLabel: TextView
    private lateinit var verdictText: TextView
    private lateinit var verdictDetail: TextView
    private lateinit var agreementText: TextView
    private lateinit var progress: LinearProgressIndicator
    private lateinit var statusText: TextView
    private lateinit var chart: FrameScoreChartView
    private lateinit var thumbStrip: LinearLayout
    private lateinit var modelInfo: TextView
    private lateinit var modelToggle: MaterialButtonToggleGroup
    private lateinit var modelHint: TextView
    private lateinit var warningText: TextView
    private lateinit var selfTestButton: MaterialButton

    // ---- state
    private var player: ExoPlayer? = null
    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    @Volatile private var engine: DeepfakeEngine? = null
    /** Both models stay loaded once used, so switching back is instant. */
    private val engines = ConcurrentHashMap<ModelProfile, DeepfakeEngine>()
    private var profile = ModelProfile.SPECIALIST
    private val jobId = AtomicInteger(0)
    private var currentUri: Uri? = null
    private var pendingAnalysis = false
    private var frameTimes = LongArray(0)
    private var badgePulse: ObjectAnimator? = null

    private val pickVideo =
        registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
            if (uri != null) onVideoSelected(uri)
        }

    private val pickReferenceFolder =
        registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { tree ->
            if (tree != null) runSelfTest(tree)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()

        player = ExoPlayer.Builder(this).build().also {
            it.repeatMode = Player.REPEAT_MODE_ONE
            playerView.player = it
        }
        pickButton.setOnClickListener {
            pickVideo.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
        }
        emptyState.setOnClickListener { pickButton.performClick() }
        reanalyzeButton.setOnClickListener { startAnalysis() }
        chart.onBarClick = { seekToSample(it) }
        selfTestButton.setOnClickListener {
            MaterialAlertDialogBuilder(this)
                .setTitle(R.string.selftest_intro_title)
                .setMessage(R.string.selftest_intro)
                .setPositiveButton(R.string.selftest_choose) { _, _ -> pickReferenceFolder.launch(null) }
                .setNegativeButton(R.string.cancel, null)
                .show()
        }

        profile = runCatching {
            ModelProfile.valueOf(prefs().getString(PREF_MODEL, ModelProfile.SPECIALIST.name)!!)
        }.getOrDefault(ModelProfile.SPECIALIST)
        modelToggle.check(if (profile == ModelProfile.GENERALIST) R.id.btnGeneralist else R.id.btnSpecialist)
        modelToggle.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (isChecked) {
                val chosen = if (checkedId == R.id.btnGeneralist) ModelProfile.GENERALIST else ModelProfile.SPECIALIST
                if (chosen != profile) switchModel(chosen)
            }
        }

        gauge.reset()
        showIdle()
        loadEngine(profile)
    }

    private fun prefs() = getSharedPreferences("settings", MODE_PRIVATE)

    /** Cancel any running analysis, load the other model if needed, and re-run on the current video. */
    private fun switchModel(chosen: ModelProfile) {
        profile = chosen
        prefs().edit().putString(PREF_MODEL, chosen.name).apply()
        jobId.incrementAndGet()
        engine = null
        stopBadge()
        if (currentUri != null) {
            pendingAnalysis = true
            showAnalyzing()
        } else {
            showIdle()
        }
        loadEngine(chosen)
    }

    private fun bindViews() {
        playerView = findViewById(R.id.playerView)
        emptyState = findViewById(R.id.emptyState)
        scanBadge = findViewById(R.id.scanBadge)
        modelChip = findViewById(R.id.modelChip)
        videoName = findViewById(R.id.videoName)
        pickButton = findViewById(R.id.pickButton)
        reanalyzeButton = findViewById(R.id.reanalyzeButton)
        gauge = findViewById(R.id.gauge)
        verdictLabel = findViewById(R.id.verdictLabel)
        verdictText = findViewById(R.id.verdictText)
        verdictDetail = findViewById(R.id.verdictDetail)
        agreementText = findViewById(R.id.agreementText)
        progress = findViewById(R.id.progress)
        statusText = findViewById(R.id.statusText)
        chart = findViewById(R.id.chart)
        thumbStrip = findViewById(R.id.thumbStrip)
        modelInfo = findViewById(R.id.modelInfo)
        modelToggle = findViewById(R.id.modelToggle)
        modelHint = findViewById(R.id.modelHint)
        warningText = findViewById(R.id.warningText)
        selfTestButton = findViewById(R.id.selfTestButton)
    }

    // ------------------------------------------------------------------ model
    private fun loadEngine(target: ModelProfile) {
        setChip(getString(R.string.chip_loading), COLOR_MUTED)
        modelHint.text = ""
        worker.execute {
            try {
                val e = engines.getOrPut(target) { DeepfakeEngine(applicationContext, target) }
                main.post {
                    if (profile != target || isFinishing) return@post   // user switched again meanwhile
                    engine = e
                    showModelDetails(e)
                    if (pendingAnalysis) { pendingAnalysis = false; startAnalysis() }
                }
            } catch (t: Throwable) {
                main.post {
                    if (profile != target) return@post
                    setChip("Model error", COLOR_FAKE)
                    statusText.text = getString(R.string.status_model_error, t.message ?: t.javaClass.simpleName)
                }
            }
        }
    }

    private fun showModelDetails(e: DeepfakeEngine) {
        val c = e.config
        val specialist = e.profile == ModelProfile.SPECIALIST
        setChip(
            getString(R.string.chip_ready, getString(if (specialist) R.string.chip_specialist else R.string.chip_generalist)),
            COLOR_REAL
        )
        val auc = auc(c.sourceTestAuc)
        modelHint.text = if (specialist) getString(R.string.hint_specialist, auc, auc(c.crossDatasetAuc))
        else getString(R.string.hint_generalist, auc, auc(c.crossDatasetAuc))
        modelInfo.text = if (c.crossDataset != null) getString(
            R.string.model_info_cross, c.trainedOnLabel, auc, c.crossDataset, auc(c.crossDatasetAuc),
            c.frames, c.inputSize
        ) else getString(R.string.model_info, c.trainedOnLabel, auc, c.frames, c.inputSize)
    }

    private fun auc(v: Double): String = if (v.isNaN()) "—" else String.format(Locale.US, "%.3f", v)

    // ------------------------------------------------------------------ video
    private fun onVideoSelected(uri: Uri) {
        currentUri = uri
        emptyState.visibility = View.GONE
        playerView.visibility = View.VISIBLE
        videoName.text = displayName(uri)
        videoName.visibility = View.VISIBLE
        player?.apply {
            setMediaItem(MediaItem.fromUri(uri))
            prepare()
            playWhenReady = true
        }
        startAnalysis()
    }

    private fun seekToSample(index: Int) {
        if (index in frameTimes.indices) {
            player?.seekTo(frameTimes[index])
            chart.highlight(index)
        }
    }

    // ------------------------------------------------------------------ analysis
    private fun startAnalysis() {
        val uri = currentUri ?: return
        val e = engine
        if (e == null) {
            pendingAnalysis = true
            statusText.text = getString(R.string.status_waiting_model)
            return
        }
        val id = jobId.incrementAndGet()
        showAnalyzing()
        worker.execute {
            try {
                e.analyze(this, uri, { jobId.get() != id }, object : AnalysisListener {
                    override fun onStart(totalFrames: Int, frameTimesMs: LongArray) = ui(id) {
                        frameTimes = frameTimesMs
                        chart.reset(totalFrames, e.config.threshold.toFloat())
                        progress.max = totalFrames
                        progress.setProgressCompat(0, false)
                        statusText.text = getString(R.string.status_scanning, 0, totalFrames)
                    }

                    override fun onFrame(frame: FrameResult, runningProbability: Double?) = ui(id) {
                        onFrameScored(frame, runningProbability, e.config.threshold)
                    }

                    override fun onFinished(result: VideoResult) = ui(id) { showResult(result) }
                })
            } catch (t: Throwable) {
                ui(id) { showError(t.message ?: t.javaClass.simpleName) }
            }
        }
    }

    /** Post to the UI thread, dropping updates from an analysis that was replaced. */
    private fun ui(id: Int, block: () -> Unit) {
        main.post { if (jobId.get() == id && !isFinishing) block() }
    }

    private fun onFrameScored(frame: FrameResult, running: Double?, thr: Double) {
        val done = frame.sampleIndex + 1
        progress.setProgressCompat(done, true)
        statusText.text = getString(R.string.status_scanning, done, progress.max)
        chart.setValue(frame.sampleIndex, frame.probability?.toFloat())
        addThumbnail(frame, thr)

        if (running != null) {
            val leaning = if (running >= thr) "leaning fake" else "leaning real"
            gauge.show(
                running.toFloat(), colorForProbability(running, thr),
                percent(running), "fake score · live"
            )
            verdictText.text = getString(R.string.verdict_live)
            verdictDetail.text = getString(R.string.detail_live, leaning)
        }
    }

    private fun addThumbnail(frame: FrameResult, thr: Double) {
        val d = resources.displayMetrics.density
        val size = (58 * d).toInt()
        val view = ImageView(this).apply {
            layoutParams = LinearLayout.LayoutParams(size, size).apply { marginEnd = (8 * d).toInt() }
            scaleType = ImageView.ScaleType.CENTER_CROP
            val stroke = frame.probability?.let { colorForProbability(it, thr) } ?: Color.parseColor("#2A3850")
            background = GradientDrawable().apply {
                cornerRadius = 12 * d
                setColor(Color.parseColor("#172033"))
                setStroke((2.5f * d).toInt(), stroke)
            }
            val pad = (3 * d).toInt()
            setPadding(pad, pad, pad, pad)
            clipToOutline = true
            if (frame.thumbnail != null) setImageBitmap(frame.thumbnail)
            else setImageResource(R.drawable.ic_no_face)
            contentDescription = frame.probability?.let { "Frame ${frame.sampleIndex + 1}: fake score ${percent(it)}" }
                ?: "Frame ${frame.sampleIndex + 1}: no face"
            setOnClickListener { seekToSample(frame.sampleIndex) }
            alpha = 0f
        }
        thumbStrip.addView(view)
        view.animate().alpha(1f).setDuration(250).start()
    }

    private fun showResult(r: VideoResult) {
        stopBadge()
        progress.visibility = View.GONE
        reanalyzeButton.isEnabled = true
        val seconds = String.format(Locale.US, "%.1f", r.elapsedMs / 1000.0)

        when (r.verdict) {
            Verdict.NO_FACE -> {
                gauge.show(0f, COLOR_MUTED, "—", "no verdict")
                verdictLabel.text = getString(R.string.label_result)
                verdictText.text = getString(R.string.verdict_no_face)
                verdictText.setTextColor(COLOR_MUTED)
                verdictDetail.text = getString(R.string.detail_no_face, r.facesUsed, r.framesSampled)
                agreementText.visibility = View.GONE
            }
            else -> {
                val fake = r.verdict == Verdict.FAKE
                val color = if (fake) COLOR_FAKE else COLOR_REAL
                gauge.show(r.confidence.toFloat(), color, percent(r.confidence), "confidence")
                verdictLabel.text = getString(R.string.label_result)
                verdictText.text = getString(if (fake) R.string.verdict_fake else R.string.verdict_real)
                verdictText.setTextColor(color)
                verdictDetail.text = getString(
                    R.string.detail_result, percent(r.fakeProbability), percent(r.threshold)
                )
                agreementText.text = getString(R.string.agreement, r.agreeingFrames, r.facesUsed)
                agreementText.visibility = View.VISIBLE
                if (r.confidence < LOW_CONFIDENCE) {
                    agreementText.text = getString(R.string.agreement_low, r.agreeingFrames, r.facesUsed)
                }
            }
        }
        statusText.text = getString(R.string.status_done, seconds, r.facesUsed, r.framesSampled)
        showWarnings(r)
        pulse(verdictText)
    }

    private fun showWarnings(r: VideoResult) {
        if (r.warnings.isEmpty()) {
            warningText.visibility = View.GONE
            return
        }
        val lines = mutableListOf(getString(R.string.warn_title))
        for (w in r.warnings) {
            lines += when (w) {
                InputWarning.DARK -> getString(R.string.warn_dark, r.medianBrightness.toInt())
                InputWarning.SMALL_FACE -> getString(R.string.warn_small_face, r.medianFacePx.toInt())
                InputWarning.SEVERAL_FACES -> getString(R.string.warn_several_faces)
                InputWarning.FEW_FACES -> getString(R.string.warn_few_faces, r.facesUsed, r.framesSampled)
            }
        }
        warningText.text = lines.joinToString("\n")
        warningText.visibility = View.VISIBLE
    }

    private fun showError(message: String) {
        stopBadge()
        progress.visibility = View.GONE
        reanalyzeButton.isEnabled = currentUri != null
        verdictText.text = getString(R.string.verdict_error)
        verdictText.setTextColor(COLOR_FAKE)
        verdictDetail.text = message
        statusText.text = ""
    }

    // ------------------------------------------------------------------ UI states
    private fun showIdle() {
        verdictLabel.text = getString(R.string.label_result)
        verdictText.text = getString(R.string.verdict_idle)
        verdictText.setTextColor(Color.parseColor("#F2F6FC"))
        verdictDetail.text = getString(R.string.detail_idle)
        agreementText.visibility = View.GONE
        warningText.visibility = View.GONE
        progress.visibility = View.GONE
        statusText.text = ""
        reanalyzeButton.isEnabled = currentUri != null
    }

    private fun showAnalyzing() {
        gauge.reset()
        thumbStrip.removeAllViews()
        chart.reset(0, 0.5f)
        verdictLabel.text = getString(R.string.label_live)
        verdictText.text = getString(R.string.verdict_scanning)
        verdictText.setTextColor(Color.parseColor("#F2F6FC"))
        verdictDetail.text = getString(R.string.detail_scanning)
        agreementText.visibility = View.GONE
        warningText.visibility = View.GONE
        progress.visibility = View.VISIBLE
        progress.setProgressCompat(0, false)
        reanalyzeButton.isEnabled = false
        startBadge()
    }

    private fun startBadge() {
        scanBadge.visibility = View.VISIBLE
        badgePulse?.cancel()
        badgePulse = ObjectAnimator.ofFloat(scanBadge, View.ALPHA, 1f, 0.35f).apply {
            duration = 700
            repeatMode = ValueAnimator.REVERSE
            repeatCount = ValueAnimator.INFINITE
            start()
        }
    }

    private fun stopBadge() {
        badgePulse?.cancel()
        scanBadge.alpha = 1f
        scanBadge.visibility = View.GONE
    }

    private fun pulse(v: View) {
        v.scaleX = 0.92f; v.scaleY = 0.92f; v.alpha = 0f
        v.animate().scaleX(1f).scaleY(1f).alpha(1f).setDuration(380).start()
    }

    private fun setChip(text: String, color: Int) {
        modelChip.text = text
        modelChip.setTextColor(color)
    }

    // ------------------------------------------------------------------ on-device self-test
    private data class Reference(val name: String, val label: String, val probability: Double, val meanLogit: Double)

    /** reference_predictions.csv from the model bundle: what the Python pipeline gave for 20 test videos. */
    private fun loadReference(p: ModelProfile): List<Reference> =
        assets.open("${p.assetDir}/reference_predictions.csv").bufferedReader().readLines().drop(1)
            .filter { it.isNotBlank() }
            .map { line ->
                val c = line.split(",", limit = 7)   // frame_logits (quoted list) is the last column
                Reference(c[0].substringAfterLast('/'), c[1], c[3].toDouble(), c[4].toDouble())
            }

    private fun listFolder(tree: Uri): Map<String, Uri> {
        val out = HashMap<String, Uri>()
        val children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, DocumentsContract.getTreeDocumentId(tree))
        contentResolver.query(
            children,
            arrayOf(DocumentsContract.Document.COLUMN_DOCUMENT_ID, DocumentsContract.Document.COLUMN_DISPLAY_NAME),
            null, null, null
        )?.use { c ->
            while (c.moveToNext()) {
                out[c.getString(1)] = DocumentsContract.buildDocumentUriUsingTree(tree, c.getString(0))
            }
        }
        return out
    }

    private fun runSelfTest(tree: Uri) {
        val e = engine ?: return
        val id = jobId.incrementAndGet()          // stops any running analysis
        stopBadge()
        showIdle()
        verdictText.text = getString(R.string.selftest_intro_title)
        selfTestButton.isEnabled = false
        progress.visibility = View.VISIBLE
        worker.execute {
            val rows = ArrayList<String>()
            try {
                val refs = loadReference(e.profile)
                val files = listFolder(tree)
                val matched = refs.filter { it.name in files }
                if (matched.isEmpty()) {
                    ui(id) { finishSelfTest(); showDialog(getString(R.string.selftest_intro_title), getString(R.string.selftest_none)) }
                    return@execute
                }
                val thr = e.config.threshold
                val dp = ArrayList<Double>()
                val dl = ArrayList<Double>()
                var agree = 0
                var disagreeClear = 0
                rows += "file,label,ref_probability,app_probability,ref_mean_logit,app_mean_logit,abs_dlogit,ref_verdict,app_verdict,agree"
                val lines = ArrayList<String>()
                for ((k, ref) in matched.withIndex()) {
                    ui(id) {
                        progress.max = matched.size
                        progress.setProgressCompat(k, true)
                        statusText.text = getString(R.string.selftest_running, k + 1, matched.size)
                    }
                    val r = e.analyzeBlocking(this, files.getValue(ref.name)) { jobId.get() != id }
                        ?: run { main.post { selfTestButton.isEnabled = true }; return@execute }
                    val refFake = ref.probability >= thr
                    val appFake = r.verdict == Verdict.FAKE
                    val same = r.verdict != Verdict.NO_FACE && refFake == appFake
                    if (same) agree++ else if (kotlin.math.abs(ref.probability - thr) >= BORDERLINE) disagreeClear++
                    val dLogit = kotlin.math.abs(r.meanLogit - ref.meanLogit)
                    if (!r.fakeProbability.isNaN()) dp.add(kotlin.math.abs(r.fakeProbability - ref.probability))
                    if (!dLogit.isNaN()) dl.add(dLogit)
                    rows += listOf(ref.name, ref.label, fmt(ref.probability, 4), fmt(r.fakeProbability, 4),
                        fmt(ref.meanLogit, 3), fmt(r.meanLogit, 3), fmt(dLogit, 3),
                        if (refFake) "fake" else "real", r.verdict.name.lowercase(Locale.US), same.toString()).joinToString(",")
                    lines += String.format(Locale.US, "%s %-20s %s  ref %.3f  app %.3f  Δlogit %.2f",
                        if (same) "✓" else "✗", ref.name.take(20), ref.label.padEnd(4), ref.probability,
                        r.fakeProbability, dLogit)
                }
                val medDp = DeepfakeEngine.median(dp)
                val maxDl = dl.maxOrNull() ?: Double.NaN
                val pass = disagreeClear == 0 && medDp <= MAX_MEDIAN_DP
                val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                val report = File(getExternalFilesDir(null), "selftest_${e.profile.assetDir}_$stamp.csv")
                runCatching { report.writeText(rows.joinToString("\n")) }
                val summary = String.format(Locale.US,
                    "Model: %s\nVideos matched: %d\nSame verdict as Python: %d of %d\nMedian |Δ probability|: %.3f\n" +
                    "Largest |Δ mean logit|: %.2f\nPass rule: no clear disagreement and median |Δp| ≤ %.2f\n\n",
                    e.config.trainedOnLabel, matched.size, agree, matched.size, medDp, maxDl, MAX_MEDIAN_DP) +
                    lines.joinToString("\n") + "\n\nReport: ${report.name}"
                val title = getString(if (pass) R.string.selftest_title_pass else R.string.selftest_title_check,
                    "$agree/${matched.size}")
                ui(id) { finishSelfTest(); showDialog(title, summary) }
            } catch (t: Throwable) {
                ui(id) { finishSelfTest(); showDialog(getString(R.string.selftest_intro_title), t.message ?: t.javaClass.simpleName) }
            }
        }
    }

    private fun finishSelfTest() {
        selfTestButton.isEnabled = true
        showIdle()
    }

    private fun showDialog(title: String, message: String) {
        val dialog = MaterialAlertDialogBuilder(this)
            .setTitle(title)
            .setMessage(message)
            .setPositiveButton(R.string.close, null)
            .show()
        dialog.findViewById<TextView>(android.R.id.message)?.apply {
            typeface = Typeface.MONOSPACE
            textSize = 11f
        }
    }

    private fun fmt(v: Double, digits: Int): String =
        if (v.isNaN()) "" else String.format(Locale.US, "%.${digits}f", v)

    // ------------------------------------------------------------------ helpers
    private fun displayName(uri: Uri): String =
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        } ?: uri.lastPathSegment ?: "Selected video"

    private fun percent(v: Double): String = String.format(Locale.US, "%.0f%%", v * 100.0)

    private fun colorForProbability(p: Double, thr: Double): Int = when {
        p >= thr -> COLOR_FAKE
        p >= thr * 0.6 -> COLOR_AMBER
        else -> COLOR_REAL
    }

    override fun onStop() {
        super.onStop()
        player?.pause()
    }

    override fun onDestroy() {
        jobId.incrementAndGet()
        stopBadge()
        player?.release()
        player = null
        worker.execute { engines.values.forEach { runCatching { it.close() } } }
        worker.shutdown()
        super.onDestroy()
    }

    companion object {
        private val COLOR_REAL = Color.parseColor("#22C55E")
        private val COLOR_FAKE = Color.parseColor("#F43F5E")
        private val COLOR_AMBER = Color.parseColor("#F59E0B")
        private val COLOR_MUTED = Color.parseColor("#8A96AB")
        private const val LOW_CONFIDENCE = 0.65
        private const val PREF_MODEL = "model_profile"
        /** Reference probabilities this close to the threshold may legitimately flip between decoders. */
        private const val BORDERLINE = 0.05
        private const val MAX_MEDIAN_DP = 0.05
    }
}
