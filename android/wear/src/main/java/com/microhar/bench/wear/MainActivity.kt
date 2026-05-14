package com.microhar.bench.wear

import android.os.Bundle
import android.os.PowerManager
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.microhar.bench.wear.databinding.ActivityMainBinding
import kotlinx.coroutines.Job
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

        // Acquire partial wake lock — keeps CPU running even if screen times out
        val pm = getSystemService(POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "microhar:bench").apply {
            acquire(60L * 60L * 1000L)  // 1 hour max
        }

        setRunning(true)
        appendLog("\n=== $label ===")
        appendLog("Idle ${durationSec}s + Infer ${durationSec}s")

        currentJob = lifecycleScope.launch {
            try {
                val result = runner.run(
                    modelAssetPath = assetPath,
                    modelLabel = label,
                    idleDurationMs = durationSec * 1000L,
                    inferenceDurationMs = durationSec * 1000L,
                )
                logger.append(result, deviceLabel = "watch")
                appendLog(
                    "${"%.1f".format(result.inference.latencyUsMean / 1000.0)}ms\n" +
                        "Cnt: ${"%.0f".format(result.idle.deltaUAhPerSecond)}/${"%.0f".format(result.inference.deltaUAhPerSecond)} µAh/s\n" +
                        "Cur: ${"%.0f".format(result.idle.currentUaMean)}/${"%.0f".format(result.inference.currentUaMean)} µA\n" +
                        "E(cnt): ${"%.2f".format(result.energyPerInferenceUJ_counter)} µJ\n" +
                        "E(cur): ${"%.2f".format(result.energyPerInferenceUJ_current)} µJ\n" +
                        "${"%.1f".format(result.idle.tempStartC)}→${"%.1f".format(result.inference.tempEndC)}°C"
                )
            } catch (t: Throwable) {
                appendLog("ERR: ${t.message?.take(80)}")
            } finally {
                wakeLock?.release()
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
