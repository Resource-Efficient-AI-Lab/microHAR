package com.microhar.bench

import android.os.Bundle
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.microhar.bench.databinding.ActivityMainBinding
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var logger: CsvLogger
    private val runner by lazy { BenchmarkRunner(this) }
    private var currentJob: Job? = null

    // Models bundled in assets/models/. Display label -> asset path.
    private val models: List<Pair<String, String>> = listOf(
        "tinier_tf_paa_lite_f2 (3.5K, 47K MACs)" to "models/tinier_tf_paa_lite_f2_fp32.onnx",
        "tinier_tf_paa       (9.5K, 120K MACs)" to "models/tinier_tf_paa_fp32.onnx",
        "tinier_tf_paa_fat32 (12.4K, 123K MACs)" to "models/tinier_tf_paa_fat32_fp32.onnx",
        "tinier_tf           (9.8K, 232K MACs)" to "models/tinier_tf_fp32.onnx",
        "tinierhar           (9.6K, 500K MACs)" to "models/tinierhar_fp32.onnx",
        "microbi_convlstm    (10.5K, 436K MACs)" to "models/microbi_convlstm_fp32.onnx",
        "mlp_mixer           (421.7K, 562K MACs)" to "models/mlp_mixer_fp32.onnx",
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Keep screen on so doze doesn't kick in mid-benchmark
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        logger = CsvLogger(this)
        binding.tvCsvPath.text = getString(R.string.csv_path_fmt, logger.path())

        binding.spModel.adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_dropdown_item,
            models.map { it.first },
        )
        binding.etIdleSec.setText("300")
        binding.etInferSec.setText("300")

        binding.btnRun.setOnClickListener { startBenchmark() }
        binding.btnCancel.setOnClickListener {
            currentJob?.cancel()
            appendLog("\n[cancelled]")
            setRunning(false)
        }

        lifecycleScope.launch {
            runner.progress.collect { binding.tvProgress.text = it }
        }
    }

    private fun startBenchmark() {
        val idx = binding.spModel.selectedItemPosition.coerceAtLeast(0)
        val (label, assetPath) = models[idx]
        val idleSec = binding.etIdleSec.text.toString().toIntOrNull() ?: 300
        val inferSec = binding.etInferSec.text.toString().toIntOrNull() ?: 300

        setRunning(true)
        appendLog("\n=== $label ===")
        appendLog("Idle ${idleSec}s + Inference ${inferSec}s")
        appendLog("Reminder: airplane mode ON, brightness fixed, charger UNPLUGGED.")

        currentJob = lifecycleScope.launch {
            try {
                val result = runner.run(
                    modelAssetPath = assetPath,
                    modelLabel = label,
                    idleDurationMs = idleSec * 1000L,
                    inferenceDurationMs = inferSec * 1000L,
                )
                logger.append(result, deviceLabel = "phone")
                appendLog(
                    """
                    Done. Latency: ${"%.1f".format(result.inference.latencyUsMean / 1000.0)} ± ${"%.2f".format(result.inference.latencyUsStd / 1000.0)} ms
                    Counter — idle ${"%.2f".format(result.idle.deltaUAhPerSecond)} / infer ${"%.2f".format(result.inference.deltaUAhPerSecond)} µAh/s
                    Current — idle ${"%.0f".format(result.idle.currentUaMean)} / infer ${"%.0f".format(result.inference.currentUaMean)} µA
                    Energy (counter):  ${"%.3f".format(result.energyPerInferenceUJ_counter)} µJ/inference
                    Energy (current):  ${"%.3f".format(result.energyPerInferenceUJ_current)} µJ/inference
                    Temp: ${"%.1f".format(result.idle.tempStartC)} → ${"%.1f".format(result.inference.tempEndC)} °C
                    """.trimIndent()
                )
            } catch (t: Throwable) {
                appendLog("ERROR: ${t.javaClass.simpleName}: ${t.message}")
            } finally {
                setRunning(false)
            }
        }
    }

    private fun setRunning(running: Boolean) {
        binding.btnRun.isEnabled = !running
        binding.btnCancel.isEnabled = running
        binding.spModel.isEnabled = !running
        binding.etIdleSec.isEnabled = !running
        binding.etInferSec.isEnabled = !running
        binding.progressBar.visibility = if (running) View.VISIBLE else View.GONE
    }

    private fun appendLog(s: String) {
        binding.tvLog.append(s + "\n")
        binding.svLog.post { binding.svLog.fullScroll(View.FOCUS_DOWN) }
    }
}
