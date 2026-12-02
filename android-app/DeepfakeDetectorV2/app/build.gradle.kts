plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.example.deepfakedetector.v2"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        // Different id from the original app, so both can be installed side by side.
        applicationId = "com.example.deepfakedetector.v2"
        minSdk = 28            // MediaMetadataRetriever.getFrameAtIndex (frame-exact, repeatable reads)
        targetSdk = 37
        versionCode = 2
        versionName = "2.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
}

dependencies {
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.core.ktx)
    implementation(libs.material)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.30.0")
    implementation("org.opencv:opencv:4.13.0")
    implementation("androidx.media3:media3-exoplayer:1.11.1")
    implementation("androidx.media3:media3-ui:1.11.1")
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
}
