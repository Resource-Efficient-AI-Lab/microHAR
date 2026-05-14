package com.microhar.bench.wear

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer
import kotlin.random.Random

/**
 * Wraps an ONNX Runtime session, holds a reusable input tensor, and provides
 * `runOnce()` returning per-inference latency in nanoseconds.
 *
 * Single-threaded execution is forced via SessionOptions to match the
 * "mobile-realistic" profile we used in package.py.
 */
class OnnxBenchmark(
    context: Context,
    modelAssetPath: String,
    private val inputShape: LongArray = longArrayOf(1, 128, 9),
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val inputData: FloatArray
    private val inputBuffer: FloatBuffer

    init {
        val modelBytes = context.assets.open(modelAssetPath).use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelBytes, opts)
        inputName = session.inputNames.first()

        val size = inputShape.fold(1L) { acc, dim -> acc * dim }.toInt()
        inputData = FloatArray(size).also { arr ->
            val rng = Random(42)
            for (i in arr.indices) arr[i] = rng.nextFloat() * 2f - 1f  // [-1, 1]
        }
        inputBuffer = FloatBuffer.wrap(inputData)
    }

    /** Returns elapsed nanoseconds. */
    fun runOnce(): Long {
        inputBuffer.rewind()
        OnnxTensor.createTensor(env, inputBuffer, inputShape).use { tensor ->
            val start = System.nanoTime()
            session.run(mapOf(inputName to tensor)).use { /* discard outputs */ }
            return System.nanoTime() - start
        }
    }

    fun close() {
        session.close()
    }
}
