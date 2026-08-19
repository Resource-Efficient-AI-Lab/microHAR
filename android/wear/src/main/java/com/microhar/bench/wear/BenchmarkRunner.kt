package com.microhar.bench.wear

import android.content.Context
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlin.math.abs

/**
 * Orchestrates one benchmark run: idle baseline -> inference loop, then computes
 * energy/inference via TWO independent methods so they can cross-check:
 *
 *   1. counter-delta method: charge-counter µAh delta over the phase, subtract
 *      idle baseline, multiply by mean voltage. Resolution-limited (~1 mAh on
 *      Galaxy S9), so the phase must be long enough to register multiple ticks.
 *   2. current_now method: poll BATTERY_PROPERTY_CURRENT_NOW (instantaneous µA)
 *      every 1 s, average across phase, subtract idle mean, multiply by mean
 *      voltage and duration. Sidesteps counter resolution; relies on the device
 *      reporting current_now correctly (Galaxy S9 does).
 *
 * Unit derivation (both methods):
 *   Method 1 (counter):  µAh × V_mV × 3.6   = µJ   (1 µAh × 1 V = 3600 µJ; mV → ×1e-3)
 *   Method 2 (current):  µA × V_mV × s × 1e-3 = µJ (µA × V × s = µJ; mV → ×1e-3)
 */
class BenchmarkRunner(
    private val context: Context,
) {

    data class PhaseStats(
        val durationMs: Long,
        val chargeStartUAh: Long,
        val chargeEndUAh: Long,
        val voltageMvMean: Float,
        val currentUaMean: Double,        // |mean(currentNowUA)| over phase; always ≥ 0 on discharge
        val tempStartC: Float,
        val tempEndC: Float,
        val inferenceCount: Long,
        val latencyUsMean: Double,
        val latencyUsStd: Double,
        val latencyUsP50: Long,
        val latencyUsP95: Long,
    ) {
        /** µAh/s drain from cumulative-counter delta. Resolution-limited. */
        val deltaUAhPerSecond: Double
            get() = (chargeStartUAh - chargeEndUAh) * 1000.0 / durationMs
    }

    data class Result(
        val model: String,
        val idle: PhaseStats,
        val inference: PhaseStats,
    ) {
        /**
         * Auto-detected scale factor to convert the raw current_now reading into µA.
         * Android docs say current_now is in µA, but Samsung firmware (incl. Galaxy S9)
         * commonly returns mA. We compare the inference-phase counter-implied current
         * (µAh/s × 3600 = µA, always-true unit) against the measured current_now value
         * and snap to the nearest power-of-1000 to recover the true scale.
         *   ratio ≈ 1     → already in µA      → scale = 1
         *   ratio ≈ 1000  → reading is in mA   → scale = 1000
         */
        val currentNowScale: Double
            get() {
                if (inference.currentUaMean <= 0.0) return 1.0
                val counterImpliedUA = inference.deltaUAhPerSecond * 3600.0
                if (counterImpliedUA <= 0.0) return 1.0
                val hint = counterImpliedUA / inference.currentUaMean
                return when {
                    hint > 30.0 -> 1000.0
                    hint < 0.033 -> 0.001  // unlikely (would mean reading was in nA)
                    else -> 1.0
                }
            }

        /** µJ/inference via counter-delta method. Biased high if idle phase is below counter resolution. */
        val energyPerInferenceUJ_counter: Double
            get() {
                val drainDeltaUAhPerS = inference.deltaUAhPerSecond - idle.deltaUAhPerSecond
                val totalUAh = drainDeltaUAhPerS * (inference.durationMs / 1000.0)
                val voltage = (idle.voltageMvMean + inference.voltageMvMean) / 2.0
                val totalUJ = totalUAh * voltage * 3.6e-3 * 1000.0
                return if (inference.inferenceCount > 0) totalUJ / inference.inferenceCount else Double.NaN
            }

        /** µJ/inference via current_now sampling. Applies auto-detected unit scale. */
        val energyPerInferenceUJ_current: Double
            get() {
                val scale = currentNowScale
                val attributableUA = (inference.currentUaMean - idle.currentUaMean) * scale
                val voltage = (idle.voltageMvMean + inference.voltageMvMean) / 2.0
                val totalUJ = attributableUA * voltage * (inference.durationMs / 1000.0) * 1e-3
                return if (inference.inferenceCount > 0) totalUJ / inference.inferenceCount else Double.NaN
            }
    }

    private val _progress = MutableStateFlow("Idle")
    val progress: StateFlow<String> = _progress

    suspend fun run(
        modelAssetPath: String,
        modelLabel: String,
        idleDurationMs: Long,
        inferenceDurationMs: Long,
        inputChannels: Int = 9,
    ): Result = coroutineScope {
        val probe = BatteryProbe(context)

        // --- Phase A: idle baseline -----------------------------------------
        _progress.value = "$modelLabel — idle baseline (${idleDurationMs / 1000}s)…"
        val idleStart = probe.snapshot()
        val idleVoltage = arrayListOf(idleStart.voltageMv)
        val idleCurrent = arrayListOf(abs(idleStart.currentNowUA).toDouble())
        val idleStartMs = System.currentTimeMillis()
        var lastIdleSample = idleStartMs
        while (isActive && System.currentTimeMillis() - idleStartMs < idleDurationMs) {
            delay(1_000)
            val now = System.currentTimeMillis()
            if (now - lastIdleSample >= 1_000) {
                val s = probe.snapshot()
                idleVoltage.add(s.voltageMv)
                idleCurrent.add(abs(s.currentNowUA).toDouble())
                lastIdleSample = now
            }
        }
        val idleEnd = probe.snapshot()
        val idleStats = PhaseStats(
            durationMs = idleEnd.timestampMs - idleStart.timestampMs,
            chargeStartUAh = idleStart.chargeCounterUAh,
            chargeEndUAh = idleEnd.chargeCounterUAh,
            voltageMvMean = idleVoltage.average().toFloat(),
            currentUaMean = idleCurrent.average(),
            tempStartC = idleStart.tempC,
            tempEndC = idleEnd.tempC,
            inferenceCount = 0,
            latencyUsMean = 0.0,
            latencyUsStd = 0.0,
            latencyUsP50 = 0,
            latencyUsP95 = 0,
        )

        // --- Phase B: inference loop ----------------------------------------
        _progress.value = "$modelLabel — loading model…"
        val bench = OnnxBenchmark(context, modelAssetPath, longArrayOf(1, 128, inputChannels.toLong()))
        try {
            _progress.value = "$modelLabel — inference (${inferenceDurationMs / 1000}s)…"
            val inferStart = probe.snapshot()
            val voltage = arrayListOf(inferStart.voltageMv)
            val current = arrayListOf(abs(inferStart.currentNowUA).toDouble())
            val latencies = ArrayList<Long>(50_000)
            val startMs = System.currentTimeMillis()
            var lastBatterySample = startMs
            while (isActive && System.currentTimeMillis() - startMs < inferenceDurationMs) {
                latencies.add(bench.runOnce())
                val now = System.currentTimeMillis()
                if (now - lastBatterySample >= 1_000) {
                    val s = probe.snapshot()
                    voltage.add(s.voltageMv)
                    current.add(abs(s.currentNowUA).toDouble())
                    lastBatterySample = now
                }
            }
            val inferEnd = probe.snapshot()
            voltage.add(inferEnd.voltageMv)
            current.add(abs(inferEnd.currentNowUA).toDouble())

            val latUsArr = LongArray(latencies.size) { latencies[it] / 1000 }
            val meanUs = latUsArr.average()
            val varUs = latUsArr.map { (it - meanUs) * (it - meanUs) }.average()
            val sortedUs = latUsArr.sortedArray()
            val p50 = if (sortedUs.isNotEmpty()) sortedUs[sortedUs.size / 2] else 0L
            val p95 = if (sortedUs.isNotEmpty()) sortedUs[(sortedUs.size * 95 / 100).coerceAtMost(sortedUs.size - 1)] else 0L

            val inferStats = PhaseStats(
                durationMs = inferEnd.timestampMs - inferStart.timestampMs,
                chargeStartUAh = inferStart.chargeCounterUAh,
                chargeEndUAh = inferEnd.chargeCounterUAh,
                voltageMvMean = voltage.average().toFloat(),
                currentUaMean = current.average(),
                tempStartC = inferStart.tempC,
                tempEndC = inferEnd.tempC,
                inferenceCount = latencies.size.toLong(),
                latencyUsMean = meanUs,
                latencyUsStd = kotlin.math.sqrt(varUs),
                latencyUsP50 = p50,
                latencyUsP95 = p95,
            )

            _progress.value = "$modelLabel — done"
            Result(modelLabel, idleStats, inferStats)
        } finally {
            bench.close()
        }
    }
}
