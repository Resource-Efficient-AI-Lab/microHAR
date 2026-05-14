# microHAR Bench — Android + Wear OS power measurement

On-device inference + battery-delta energy measurement for the microHAR Pareto
champions and three published baselines. Two app modules:

| Module | Target | Models bundled |
|---|---|---|
| `:app`  | Samsung Galaxy S9 (Android 10) | 7 (paa_lite_f2, paa, paa_fat32, tinier_tf, tinierhar, microbi_convlstm, mlp_mixer) |
| `:wear` | TicWatch S2 (Wear OS 2.x, Snapdragon Wear 2100, armv7-a) | 6 (mlp_mixer dropped — 12× outlier in size) |

Both modules share four core files (`OnnxBenchmark`, `BatteryProbe`,
`BenchmarkRunner`, `CsvLogger`) — duplicated rather than factored into a library
module to keep the project simple.

## Methodology recap

Per benchmark run (one model):
1. **Phase A — idle baseline** (default 300 s): app foregrounded, screen on,
   airplane mode, no inference. Records µAh/s drain via
   `BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER`.
2. **Phase B — inference loop** (default 300 s): tight loop over random
   `(1, 128, 9)` inputs on the loaded ONNX model. Records µAh/s + per-inference
   latency (`System.nanoTime()`).
3. **Energy per inference** =
   `(driver_b µAh/s − idle_a µAh/s) × Δt × V × 3.6e-3 / count` µJ
   (full derivation in `BenchmarkRunner.Result.energyPerInferenceUJ`).

Output: one row per (model, run) appended to
`/sdcard/Android/data/com.microhar.bench(.wear)/files/bench_results.csv`.

Pull via ADB:
```
adb pull /sdcard/Android/data/com.microhar.bench/files/bench_results.csv      # phone
adb pull /sdcard/Android/data/com.microhar.bench.wear/files/bench_results.csv # watch
```

## Build & install

### One-time setup
1. Open this `android/` folder in Android Studio (Iguana or newer).
2. Let Gradle sync — it will download AGP 8.2.2, Kotlin 1.9.22, ONNX Runtime
   1.16.3, and ~50 MB of AndroidX libraries on first sync.
3. Enable **Developer Options + USB debugging** on both devices.
   - Galaxy S9: Settings → About phone → tap Build number 7×, then Developer
     options → USB debugging.
   - TicWatch S2: Settings → System → About → tap Build number 7×, then
     Developer options → ADB debugging + Debug over Wi-Fi.

### Phone install
```
adb devices                            # confirm phone is listed
./gradlew :app:installDebug            # or use Run ▶ in Android Studio
```

### Watch install (TicWatch S2 has no USB port → ADB over Wi-Fi)
1. On the watch, Developer options → "Debug over Wi-Fi" — note the IP shown.
2. On dev machine:
   ```
   adb connect <watch-ip>:5555
   adb devices                         # both phone + watch listed
   ./gradlew :wear:installDebug
   ```
3. After install, disconnect Wi-Fi debug (drains the watch battery).

## Running a benchmark

Standard protocol for one model:
1. Set device to airplane mode. Unplug charger.
2. Lock screen brightness to a fixed value (e.g. 50%).
3. Open the app. Select model. Set durations (300/300 = 10 min total).
4. Hit **Run**. Leave device alone — keep-screen-on flag prevents doze.
5. On completion: append happens automatically; UI shows the µJ/inference result.
6. Wait ~5 min for thermal cooldown before the next model run.

For statistics: run each model **3 times** (interleaved across models is fine).
Per the project memory, per-fold std on accuracy is ~0.014 — energy noise will
be larger on the watch given its small battery / sensitive thermal state.

## Caveats

- **No `EnergyConsumer` API** on Android 10 (Galaxy S9) or Wear OS 2.x — we use
  charge-counter delta, resolution ~1 mAh on Samsung. The 5-min phase is sized
  to make deltas measurable.
- **Snapdragon Wear 2100 is armv7-a (32-bit)** — ONNX Runtime 1.16.3 ships
  armeabi-v7a in its AAR; later versions may drop it.
- **Single-threaded inference** is forced via `SessionOptions` to match what we
  used in `package.py` for the desktop CPU profile and to remove core-count
  variability.
- **Random-weight inference**: the bundled ONNX files were exported with random
  weights via `package.py` (no `--checkpoint`). MACs/data movement are the same
  regardless of weight values, so energy results are valid for our purpose.
