package com.example.skinscanner

import android.Manifest
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.RequiresApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.core.content.PermissionChecker
import androidx.compose.runtime.saveable.rememberSaveable
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import com.example.skinscanner.ml.SkinModelClassifier


class MainActivity : ComponentActivity() {
    @RequiresApi(Build.VERSION_CODES.O)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                SkinScanHomeScreen()
            }
        }
    }
}

@RequiresApi(Build.VERSION_CODES.O)
@Composable
fun SkinScanHomeScreen() {
    val context = LocalContext.current

    // The image that is shown and uploaded to the ML model
    var selectedBitmap by remember { mutableStateOf<Bitmap?>(null) }

    // Gallery launcher
    val galleryLauncher =
        rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) {
                selectedBitmap = uriToBitmap(context, uri)
            }
        }

    val cameraLauncher =
        rememberLauncherForActivityResult(ActivityResultContracts.TakePicturePreview()) { bitmap: Bitmap? ->
            if (bitmap != null) {
                selectedBitmap = bitmap
            }
        }

    var showCameraDialog by remember { mutableStateOf(false) }

    val cameraPermissionLauncher =
        rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                cameraLauncher.launch(null)
            } else {
                showCameraDialog = true
            }
        }

    var resultText by rememberSaveable { mutableStateOf<String?>(null) }
    var isRunning by remember { mutableStateOf(false) }
    var errorText by rememberSaveable { mutableStateOf<String?>(null) }

    val classifier = remember {
        SkinModelClassifier(context, modelAssetName = "skin_model.tflite")
    }

    DisposableEffect(Unit) {
        onDispose { classifier.close() }
    }

    // Run the model when a new bitmap is selected
    // LaunchedEffect to run side-effects when selectedBitmap changes
    LaunchedEffect(selectedBitmap) {
        // if no bitmap, do nothing
        val bmp = selectedBitmap ?: return@LaunchedEffect

        isRunning = true
        errorText = null
        resultText = null

        try {
            // withContext(Dispatchers.Default) switches to a background thread
            val prediction = withContext(Dispatchers.Default) {
                classifier.predict(bmp)
            }

            resultText =
                "${prediction.label} (${(prediction.confidence * 100).toInt()}%)"

        } catch (e: Exception) {
            errorText = "Model error: ${e.message}"
        } finally {
            isRunning = false
        }
    }

    Scaffold(
        bottomBar = {
            // super simple bottom bar – you can style later
            NavigationBar {
                NavigationBarItem(
                    selected = true,
                    onClick = { /* already on Home */ },
                    icon = {},
                    label = { Text("Home") }
                )
                NavigationBarItem(
                    selected = false,
                    onClick = { /* TODO Explore screen */ },
                    icon = {},
                    label = { Text("Explore") }
                )
            }
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .padding(horizontal = 24.dp, vertical = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {

            Spacer(Modifier.height(16.dp))

            Text(
                text = "SkinScan",
                fontSize = 28.sp,
                fontWeight = FontWeight.Bold
            )

            Spacer(Modifier.height(4.dp))

            Text(
                text = "Check your moles in seconds.",
                fontSize = 14.sp,
                color = Color.Gray,
                textAlign = TextAlign.Center
            )

            Spacer(Modifier.height(24.dp))

            // Image Preview Card
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(220.dp)
                    .background(
                        color = Color(0xFFF1F3F6),
                        shape = RoundedCornerShape(16.dp)
                    ),
                contentAlignment = Alignment.Center
            ) {
                if (selectedBitmap == null) {
                    Text(
                        text = "No image selected",
                        color = Color.Gray
                    )
                } else {
                    Image(
                        bitmap = selectedBitmap!!.asImageBitmap(),
                        contentDescription = "Selected mole image",
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(8.dp)
                    )
                }
            }

            Spacer(Modifier.height(24.dp))

            // Gallery and Camera Buttons
            Row(
                horizontalArrangement = Arrangement.spacedBy(16.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Button(
                    onClick = { galleryLauncher.launch("image/*") },
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                ) {
                    Text("Upload Photo")
                }

                Button(
                    onClick = {
                        val hasCameraPermission =
                            ContextCompat.checkSelfPermission(
                                context,
                                Manifest.permission.CAMERA
                            ) == PermissionChecker.PERMISSION_GRANTED

                        if (hasCameraPermission) {
                            cameraLauncher.launch(null)
                        } else {
                            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                        }
                    },
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                ) {
                    Text("Take Photo")
                }
            }

            Spacer(Modifier.height(16.dp))

            Text(
                text = "Only upload a clear photo of a single mole.\n" +
                        "This app does not replace a doctor.",
                fontSize = 12.sp,
                color = Color.Gray,
                textAlign = TextAlign.Center
            )

            Column(
                modifier = Modifier.fillMaxSize(),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {

                Spacer(modifier = Modifier.height(16.dp))

                when {
                    isRunning -> {
                        CircularProgressIndicator()
                        Spacer(Modifier.height(8.dp))
                        Text("Analyzing image…", color = Color.Gray)
                    }

                    errorText != null -> {
                        Text(
                            text = errorText!!,
                            color = MaterialTheme.colorScheme.error
                        )
                    }

                    resultText != null -> {
                        Text(
                            text = "Result: $resultText",
                            fontSize = 18.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }
            }

        }
    }

    if (showCameraDialog) {
        AlertDialog(
            onDismissRequest = { showCameraDialog = false },
            title = { Text("Permission needed") },
            text = {
                Text(
                    "Camera permission is required to take photos. " +
                            "You can still upload images from your gallery."
                )
            },
            confirmButton = {
                Button(onClick = { showCameraDialog = false }) {
                    Text("OK")
                }
            }
        )
    }
}

/**
 * Convert a content Uri into a Bitmap we can display/use for ML.
 */
fun uriToBitmap(context: Context, uri: Uri): Bitmap? {
    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(context.contentResolver, uri)
            ImageDecoder.decodeBitmap(source)
        } else {
            @Suppress("DEPRECATION")
            MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
        }
    } catch (e: Exception) {
        e.printStackTrace()
        null
    }
}