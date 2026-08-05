package com.microhar.bench.wear

import android.content.Context
import android.os.Build
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Appends benchmark rows to a single CSV in the app's external files dir.
 * Path: /sdcard/Android/data/com.microhar.bench/files/bench_results.csv
 * Pull via: adb pull /sdcard/Android/data/com.microhar.bench/files/bench_results.csv
 */
class CsvLogger(context: Context) {

    private val file: File =
        File(context.getExternalFilesDir(null), "bench_results.csv")

    private val timestampFormat = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)

    init {
        if (!file.exists()) {
            file.writeText(HEADER + "\n")
        } else {
            // Schema may have drifted across app versions. If the on-disk header
            // doesn't match the current HEADER, rewrite line 1 in place so the
            // column labels line up with whatever the latest append() writes.
            val lines = file.readLines()
            val onDisk = lines.firstOrNull().orEmpty()
            if (onDisk != HEADER) {
                val rest = if (lines.isNotEmpty()) lines.drop(1) else emptyList()
                file.writeText(HEADER + "\n")
                for (l in rest) file.appendText(l + "\n")
            }
        }
    }

    fun append(result: BenchmarkRunner.Result, deviceLabel: String) {
        val row = listOf(
            timestampFormat.format(Date()),
            deviceLabel,
            Build.MODEL,
            Build.SUPPORTED_ABIS.firstOrNull() ?: "?",
            result.model,
            result.idle.durationMs.toString(),
            "%.3f".format(result.idle.deltaUAhPerSecond),
            "%.1f".format(result.idle.currentUaMean),
            result.inference.durationMs.toString(),
            "%.3f".format(result.inference.deltaUAhPerSecond),
            "%.1f".format(result.inference.currentUaMean),
            "%.1f".format(result.idle.voltageMvMean),
            "%.1f".format(result.inference.voltageMvMean),
            "%.2f".format(result.idle.tempStartC),
            "%.2f".format(result.inference.tempEndC),
            result.inference.inferenceCount.toString(),
            "%.2f".format(result.inference.latencyUsMean),
            "%.2f".format(result.inference.latencyUsStd),
            result.inference.latencyUsP50.toString(),
            result.inference.latencyUsP95.toString(),
            "%.3f".format(result.energyPerInferenceUJ_counter),
            "%.3f".format(result.energyPerInferenceUJ_current),
            "%.0f".format(result.currentNowScale),
        ).joinToString(",")
        file.appendText(row + "\n")
    }

    fun path(): String = file.absolutePath

    companion object {
        private const val HEADER =
            "timestamp,device_label,build_model,soc_abi,model," +
                "idle_duration_ms,idle_uah_per_s,idle_current_ua," +
                "infer_duration_ms,infer_uah_per_s,infer_current_ua," +
                "voltage_mv_idle,voltage_mv_infer,temp_c_start,temp_c_end," +
                "infer_count,latency_us_mean,latency_us_std,latency_us_p50,latency_us_p95," +
                "energy_uj_per_inf_counter,energy_uj_per_inf_current,current_now_scale"
    }
}
