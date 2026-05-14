package com.microhar.bench.wear

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager

/**
 * Reads device battery state for delta-µAh / temp / voltage measurement.
 *
 * BATTERY_PROPERTY_CHARGE_COUNTER is reported in µAh on Samsung (Exynos/Snapdragon)
 * devices including the Galaxy S9. Resolution is typically 1 mAh = 1000 µAh, so
 * meaningful deltas require ~5 min of sustained workload.
 *
 * Voltage and temperature come from the sticky ACTION_BATTERY_CHANGED broadcast.
 */
class BatteryProbe(private val context: Context) {

    private val batteryManager: BatteryManager =
        context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager

    data class Snapshot(
        val timestampMs: Long,
        val chargeCounterUAh: Long,   // accumulated charge since boot (µAh)
        val currentNowUA: Long,       // instantaneous current draw (µA, negative = discharging)
        val voltageMv: Int,           // pack voltage
        val tempC: Float,             // pack temperature
    )

    fun snapshot(): Snapshot {
        val charge = batteryManager.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
        val current = batteryManager.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)

        val intent: Intent? = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val voltageMv = intent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1) ?: -1
        val tempTenthsC = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1

        return Snapshot(
            timestampMs = System.currentTimeMillis(),
            chargeCounterUAh = charge,
            currentNowUA = current,
            voltageMv = voltageMv,
            tempC = if (tempTenthsC >= 0) tempTenthsC / 10f else Float.NaN,
        )
    }
}
