package com.microhar.bench.wear

import android.os.Bundle
import android.os.PowerManager
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.microhar.bench.wear.databinding.ActivityMainBinding
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var logger: CsvLogger
    private val runner by lazy { BenchmarkRunner(this) }
    private var currentJob: Job? = null
    private var wakeLock: PowerManager.WakeLock? = null

    // 6 models — mlp_mixer (421K params, 1.7MB) excluded; it's 12x outlier for the watch.
    private val models: List<Pair<String, String>> = listOf(
        "paa_lite_f2 (3.5K)" to "models/tinier_tf_paa_lite_f2_fp32.onnx",
        "paa_lite_b2 (4.2K)" to "models/tinier_tf_paa_lite_b2_fp32.onnx",
        "paa_lite (4.5K)" to "models/tinier_tf_paa_lite_fp32.onnx",
        "paa (9.5K)" to "models/tinier_tf_paa_fp32.onnx",
        "paa_fat32 (12.4K)" to "models/tinier_tf_paa_fat32_fp32.onnx",
        "tinier_tf (9.8K)" to "models/tinier_tf_fp32.onnx",
        "tinierhar (9.6K)" to "models/tinierhar_fp32.onnx",
        "microbi_lstm (10.5K)" to "models/microbi_convlstm_fp32.onnx",
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        logger = CsvLogger(this)

        binding.spModel.adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_dropdown_item,
            models.map { it.first },
        )
        // Watches: smaller default durations are friendlier but still measurable
        binding.etDuration.setText("300")
        binding.etRepeats.setText("1")
        binding.etPauseMin.setText("5")

        binding.btnRun.setOnClickListener { startBenchmark() }
        binding.btnCancel.setOnClickListener {
            currentJob?.cancel()
            appendLog("[cancelled]")
            setRunning(false)
        }

        lifecycleScope.launch {
            runner.progress.collect { binding.tvProgress.text = it }
        }
    }

    private fun startBenchmark() {
        val idx = binding.spModel.selectedItemPosition.coerceAtLeast(0)
        val (label, assetPath) = models[idx]
        val durationSec = binding.etDuration.text.toString().toIntOrNull() ?: 300
        val repeats = (binding.etRepeats.text.toString().toIntOrNull() ?: 1).coerceIn(1, 99)
        val pauseMin = (binding.etPauseMin.text.toString().toIntOrNull() ?: 0).coerceIn(0, 999)

        // Partial wake lock sized to the whole session (runs + pauses) plus margin —
        // keeps CPU running even if the screen times out mid-session.
        val sessionMs =
            repeats * (2L * durationSec + pauseMin * 60L) * 1000L + 10L * 60L * 1000L
        val pm = getSystemService(POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "microhar:bench").apply {
            acquire(sessionMs)
        }

        setRunning(true)
        appendLog("\n=== $label ===")
        appendLog("${repeats}x (idle ${durationSec}s + infer ${durationSec}s), pause ${pauseMin}m")

        currentJob = lifecycleScope.launch {
            try {
                var completed = 0
                for (rep in 1..repeats) {
                    appendLog("[run $rep/$repeats]")
                    try {
                        val result = runner.run(
                            modelAssetPath = assetPath,
                            modelLabel = label,
                            idleDurationMs = durationSec * 1000L,
                            inferenceDurationMs = durationSec * 1000L,
                        )
                        logger.append(result, deviceLabel = "watch")
                        completed++
                        appendLog(
                            "${"%.1f".format(result.inference.latencyUsMean / 1000.0)}ms\n" +
                                "Cnt: ${"%.0f".format(result.idle.deltaUAhPerSecond)}/${"%.0f".format(result.inference.deltaUAhPerSecond)} µAh/s\n" +
                                "Cur: ${"%.0f".format(result.idle.currentUaMean)}/${"%.0f".format(result.inference.currentUaMean)} µA\n" +
                                "E(cnt): ${"%.2f".format(result.energyPerInferenceUJ_counter)} µJ\n" +
                                "E(cur): ${"%.2f".format(result.energyPerInferenceUJ_current)} µJ ×${"%.0f".format(result.currentNowScale)}\n" +
                                "${"%.1f".format(result.idle.tempStartC)}→${"%.1f".format(result.inference.tempEndC)}°C"
                        )
                    } catch (ce: CancellationException) {
                        throw ce
                    } catch (t: Throwable) {
                        appendLog("ERR run $rep/$repeats: ${t.message?.take(80)}")
                    }
                    if (rep < repeats && pauseMin > 0) {
                        var remainingSec = pauseMin * 60
                        while (remainingSec > 0) {
                            binding.tvProgress.text = "cool %d:%02d, next %d/%d".format(
                                remainingSec / 60, remainingSec % 60, rep + 1, repeats,
                            )
                            val step = minOf(15, remainingSec)
                            delay(step * 1000L)
                            remainingSec -= step
                        }
                    }
                }
                appendLog("[done: $completed/$repeats logged]")
                binding.tvProgress.text = getString(R.string.idle)
            } finally {
                wakeLock?.takeIf { it.isHeld }?.release()
                wakeLock = null
                setRunning(false)
            }
        }
    }

    private fun setRunning(running: Boolean) {
        binding.btnRun.isEnabled = !running
        binding.btnCancel.isEnabled = running
        binding.spModel.isEnabled = !running
        binding.etDuration.isEnabled = !running
        binding.etRepeats.isEnabled = !running
        binding.etPauseMin.isEnabled = !running
        binding.progressBar.visibility = if (running) View.VISIBLE else View.GONE
    }

    private fun appendLog(s: String) {
        binding.tvLog.append(s + "\n")
        binding.svLog.post { binding.svLog.fullScroll(View.FOCUS_DOWN) }
    }

    override fun onDestroy() {
        super.onDestroy()
        wakeLock?.takeIf { it.isHeld }?.release()
    }
}
