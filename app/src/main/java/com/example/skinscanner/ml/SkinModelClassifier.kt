package com.example.skinscanner.ml

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import androidx.annotation.RequiresApi
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.max
import androidx.core.graphics.scale

/**
 * A simple skin model classifier using TensorFlow Lite.
 *
 * This classifier reads the model's expected input size from the tensor,
 * resizes the bitmap accordingly, and runs inference
 * It returns a a label ("Benign" or "Malignant") with confidence score.
 */
class SkinModelClassifier(
    context: Context, // helps to open the model file from assets
    modelAssetName: String = "skin_model.tflite"
) {
    //  Loads the TF lite model
    private val interpreter: Interpreter

    // loads .tflite model into memory
    init {
        // openFd opens the model file as an AssetFileDescriptor, which contains file descriptor,
        // start offset, and length
        // .use closes the afd when done
        val mapped = context.assets.openFd(modelAssetName).use { afd ->
            FileInputStream(afd.fileDescriptor).channel.map(
                FileChannel.MapMode.READ_ONLY,
                afd.startOffset,
                afd.declaredLength
            )
        }
        interpreter = Interpreter(mapped)
    }

    // The result object the prediction model returns
    data class Prediction(
        val label: String,
        val confidence: Float, // how sure the model is about the label
        val raw: FloatArray // raw output from model
    )

    /**
     * Runs model inference on the input bitmap and returns a Prediction.
     * First, it reads the model's expected input shape and type,
     * resizes the bitmap accordingly, and prepares the input buffer.
     * Then, it runs the interpreter and processes the output to determine
     * the predicted label and confidence.
     * @param bitmap The input image as a Bitmap.
     * @return Prediction containing the label, confidence, and raw output.
     */
    @RequiresApi(Build.VERSION_CODES.O)
    fun predict(bitmap: Bitmap): Prediction {

        val softwareBitmap =
            if (bitmap.config == Bitmap.Config.HARDWARE) {
                bitmap.copy(Bitmap.Config.ARGB_8888, false)
            } else {
                bitmap
            }

        // Read input tensor info at runtime (so it works even if shape changes)
        val inTensor = interpreter.getInputTensor(0)

        // the model expects the data in a specific shape and type
        // usually a [1, 224, 224, 3] - which is the batch size, height, width, channels
        val inShape = inTensor.shape()

        // FLOAT32 or UINT8 typically - what the model expects
        val inType = inTensor.dataType()

        val height = inShape[1]
        val width = inShape[2]
        val channels = inShape[3]
        require(channels == 3) { "Expected 3 channels (RGB), got $channels" }


        // resize the bitmap to the model's expected input size
        val resized = softwareBitmap.scale(width, height)

        // Allocates a memory chunk to store the image data
        val inputBuffer = when (inType) {
            // Float32 uses 4 bytes per value, Uint8 uses 1 byte per value
            DataType.FLOAT32 -> ByteBuffer.allocateDirect(4 * width * height * channels)
            DataType.UINT8 -> ByteBuffer.allocateDirect(1 * width * height * channels)
            else -> throw IllegalStateException("Unsupported input type: $inType")
        }.order(ByteOrder.nativeOrder())

        // an array to hold pixel values
        val pixels = IntArray(width * height)

        // getPixels fills the pixels array with ARGB pixel values from the bitmap
        resized.getPixels(pixels, 0, width, 0, 0, width, height)

        // Convert pixels into RGB values and write them into the buffer
        var idx = 0
        for (y in 0 until height) {
            for (x in 0 until width) {
                val p = pixels[idx++]

                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF

                when (inType) {
                    DataType.FLOAT32 -> {
                        inputBuffer.putFloat(r.toFloat())
                        inputBuffer.putFloat(g.toFloat())
                        inputBuffer.putFloat(b.toFloat())
                    }
                    DataType.UINT8 -> {
                        inputBuffer.put(r.toByte())
                        inputBuffer.put(g.toByte())
                        inputBuffer.put(b.toByte())
                    }
                    else -> Unit
                }
            }
        }

        // After writing into ByteBuffer, its position is at the end.
        // Interpreter expects the buffer position to be at the start.
        inputBuffer.rewind()

        // Output array
        val outTensor = interpreter.getOutputTensor(0)

        // shape() tells the dimensions of the output tensor, [1,1] is a single
        // probability, [1,2] is two class probabilities
        // in a sigmoid you might get an output like [0.8] meaning 80% malignant probability
        // in a softmax you might get [0.2, 0.8] meaning 20% benign, 80% malignant
        val outShape = outTensor.shape() // often [1,1] (sigmoid) or [1,2] (softmax)

        val outputFlat: FloatArray = when {
            // Common: [1,2] (batch=1, 2 classes)
            outShape.size == 2 && outShape[0] == 1 -> {
                val out2d = Array(1) { FloatArray(outShape[1]) }  // shape [1][2]
                interpreter.run(inputBuffer, out2d)
                out2d[0] // flatten -> FloatArray(2)
            }

            // Sometimes models output [2] directly
            outShape.size == 1 -> {
                val out1d = FloatArray(outShape[0])
                interpreter.run(inputBuffer, out1d)
                out1d
            }

            else -> {
                throw IllegalStateException("Unsupported output shape: ${outShape.contentToString()}")
            }
        }

        // Interpret output (handles both 1 and 2 logits/probs)
        val (label, confidence) = when (outputFlat.size) {
            1 -> {
                // Some binary models output a single sigmoid value (malignant probability)
                val pMalignant = clamp01(outputFlat[0])
                val chosen = if (pMalignant >= 0.5f) "Malignant" else "Benign"
                val conf = if (chosen == "Malignant") pMalignant else (1f - pMalignant)
                chosen to conf
            }

            2 -> {
                val benign = outputFlat[0]
                val malignant = outputFlat[1]

                val chosen = if (malignant >= benign) "Malignant" else "Benign"
                val conf = max(benign, malignant)
                chosen to conf
            }

            else -> {
                // Fallback: argmax for multi-class
                val argmax = outputFlat.indices.maxBy { outputFlat[it] }
                "Class $argmax" to outputFlat[argmax]
            }
        }

        return Prediction(
            label = label,
            confidence = confidence,
            raw = outputFlat
        )
    }

    // clamps a float value between 0 and 1
    private fun clamp01(x: Float): Float = when {
        x < 0f -> 0f
        x > 1f -> 1f
        else -> x
    }

    fun close() {
        interpreter.close()
    }
}
