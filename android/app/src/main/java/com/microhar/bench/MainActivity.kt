package com.microhar.bench

import android.os.Bundle
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.microhar.bench.databinding.ActivityMainBinding
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var logger: CsvLogger
    private val runner by lazy { BenchmarkRunner(this) }
    private var currentJob: Job? = null

    // Models bundled in assets/models/: (display label, asset path, input channels).
    // UCI HAR configs are 128x9; PAMAP2 (p2_) configs are 128x27.
    private data class ModelEntry(val label: String, val asset: String, val channels: Int)

    private val models: List<ModelEntry> = listOf(
        ModelEntry("microhar_paa_lite_f2 (3.5K, 47K MACs)", "models/microhar_paa_lite_f2_fp32.onnx", 9),
        ModelEntry("microhar_paa_lite_b2 (4.2K / 81K MACs)", "models/microhar_paa_lite_b2_fp32.onnx", 9),
        ModelEntry("microhar_paa_lite (4.5K / 115K MACs)", "models/microhar_paa_lite_fp32.onnx", 9),
        ModelEntry("microhar_paa       (9.5K, 120K MACs)", "models/microhar_paa_fp32.onnx", 9),
        ModelEntry("microhar_paa_fat32 (12.4K, 123K MACs)", "models/microhar_paa_fat32_fp32.onnx", 9),
        ModelEntry("microhar           (9.8K, 232K MACs)", "models/microhar_fp32.onnx", 9),
        ModelEntry("tinierhar           (9.6K, 500K MACs)", "models/tinierhar_fp32.onnx", 9),
        ModelEntry("microbi_convlstm    (10.5K, 436K MACs)", "models/microbi_convlstm_fp32.onnx", 9),
        ModelEntry("mlp_mixer           (421.7K, 562K MACs)", "models/mlp_mixer_fp32.onnx", 9),
        ModelEntry("tinyhar (21.4K / 3.3M MACs)", "models/tinyhar_gru_fp32.onnx", 9),
        ModelEntry("deepconvlstm (556.4K / 119.6M MACs)", "models/deepconvlstm_fp32.onnx", 9),
        ModelEntry("mobilenet1d (207.2K / 1.3M MACs)", "models/mobilenet_fp32.onnx", 9),
        ModelEntry("tcn (206.8K / 31.3M MACs)", "models/tcn_fp32.onnx", 9),
        ModelEntry("xtinyhar (285.8K / 2.5M MACs)", "models/xtinyhar_fp32.onnx", 9),
        ModelEntry("p2_microhar_paa_lite_f2 (4.8K / 169K MACs)", "models/p2_microhar_paa_lite_f2_fp32.onnx", 27),
        ModelEntry("p2_microhar_paa_lite_b2 (6.7K / 282K MACs)", "models/p2_microhar_paa_lite_b2_fp32.onnx", 27),
        ModelEntry("p2_microhar_paa_lite (7.0K / 372K MACs)", "models/p2_microhar_paa_lite_fp32.onnx", 27),
        ModelEntry("p2_microhar_paa (12.6K / 467K MACs)", "models/p2_microhar_paa_fp32.onnx", 27),
        ModelEntry("p2_microhar_paa_fat32 (17.4K / 534K MACs)", "models/p2_microhar_paa_fat32_fp32.onnx", 27),
        ModelEntry("p2_microhar (13.0K / 975K MACs)", "models/p2_microhar_fp32.onnx", 27),
        ModelEntry("p2_tinierhar (23.8K / 1264K MACs)", "models/p2_tinierhar_fp32.onnx", 27),
        ModelEntry("p2_microbi_convlstm (12.5K / 605K MACs)", "models/p2_microbi_convlstm_fp32.onnx", 27),
        ModelEntry("p2_mlp_mixer (441.7K / 8309K MACs)", "models/p2_mlp_mixer_fp32.onnx", 27),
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
            models.map { it.label },
        )
        binding.etIdleSec.setText("300")
        binding.etInferSec.setText("300")
        binding.etRepeats.setText("1")
        binding.etPauseMin.setText("5")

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
        val (label, assetPath, channels) = models[idx]
        val idleSec = binding.etIdleSec.text.toString().toIntOrNull() ?: 300
        val inferSec = binding.etInferSec.text.toString().toIntOrNull() ?: 300
        val repeats = (binding.etRepeats.text.toString().toIntOrNull() ?: 1).coerceIn(1, 99)
        val pauseMin = (binding.etPauseMin.text.toString().toIntOrNull() ?: 0).coerceIn(0, 999)

        setRunning(true)
        appendLog("\n=== $label ===")
        appendLog("$repeats run(s): idle ${idleSec}s + inference ${inferSec}s, ${pauseMin} min pause between runs")
        appendLog("Reminder: airplane mode ON, brightness fixed, charger UNPLUGGED.")

        currentJob = lifecycleScope.launch {
            try {
                var completed = 0
                for (rep in 1..repeats) {
                    appendLog("\n[run $rep/$repeats]")
                    try {
                        val result = runner.run(
                            modelAssetPath = assetPath,
                            modelLabel = label,
                            idleDurationMs = idleSec * 1000L,
                            inferenceDurationMs = inferSec * 1000L,
                            inputChannels = channels,
                        )
                        logger.append(result, deviceLabel = "phone")
                        completed++
                        appendLog(
                            """
                            Done. Latency: ${"%.1f".format(result.inference.latencyUsMean / 1000.0)} ± ${"%.2f".format(result.inference.latencyUsStd / 1000.0)} ms
                            Counter — idle ${"%.2f".format(result.idle.deltaUAhPerSecond)} / infer ${"%.2f".format(result.inference.deltaUAhPerSecond)} µAh/s
                            Current — idle ${"%.0f".format(result.idle.currentUaMean)} / infer ${"%.0f".format(result.inference.currentUaMean)} µA
                            Energy (counter):  ${"%.3f".format(result.energyPerInferenceUJ_counter)} µJ/inference
                            Energy (current):  ${"%.3f".format(result.energyPerInferenceUJ_current)} µJ/inference (current_now_scale=${"%.0f".format(result.currentNowScale)})
                            Temp: ${"%.1f".format(result.idle.tempStartC)} → ${"%.1f".format(result.inference.tempEndC)} °C
                            """.trimIndent()
                        )
                    } catch (ce: CancellationException) {
                        throw ce
                    } catch (t: Throwable) {
                        appendLog("ERROR (run $rep/$repeats): ${t.javaClass.simpleName}: ${t.message}")
                    }
                    if (rep < repeats && pauseMin > 0) {
                        var remainingSec = pauseMin * 60
                        while (remainingSec > 0) {
                            binding.tvProgress.text = "Cooldown %d:%02d — next run %d/%d".format(
                                remainingSec / 60, remainingSec % 60, rep + 1, repeats,
                            )
                            val step = minOf(15, remainingSec)
                            delay(step * 1000L)
                            remainingSec -= step
                        }
                    }
                }
                appendLog("\n[session complete: $completed/$repeats runs logged]")
                binding.tvProgress.text = getString(R.string.idle)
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
        binding.etRepeats.isEnabled = !running
        binding.etPauseMin.isEnabled = !running
        binding.progressBar.visibility = if (running) View.VISIBLE else View.GONE
    }

    private fun appendLog(s: String) {
        binding.tvLog.append(s + "\n")
        binding.svLog.post { binding.svLog.fullScroll(View.FOCUS_DOWN) }
    }
}
