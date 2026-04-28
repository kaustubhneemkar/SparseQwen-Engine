plugins {
    alias(libs.plugins.android.app)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace   = "com.edgellm"
    compileSdk  = 34

    defaultConfig {
        applicationId = "com.edgellm"
        minSdk    = 26
        targetSdk = 34
        versionCode = 1
        versionName = "0.1.0"
        // NO externalNativeBuild — no C++, no NDK, no CMake needed
    }

    // NO externalNativeBuild block — this was the root cause of your error

    buildTypes {
        release {
            isMinifyEnabled   = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    buildFeatures { compose = true }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }

    packaging {
        resources { excludes += "/META-INF/{AL2.0,LGPL2.1}" }
        // PyTorch ships .so libs — keep them uncompressed for fast dlopen
        jniLibs { useLegacyPackaging = true }
    }
}

dependencies {
    implementation(libs.core.ktx)
    implementation(libs.activity.compose)
    implementation(libs.lifecycle.vm.compose)
    implementation(libs.lifecycle.runtime.ktx)
    implementation(libs.lifecycle.runtime.compose)
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.material3)
    implementation(libs.coroutines.android)

    // ── PyTorch Android Lite ─────────────────────────────────────────
    // Loads .pt model files directly — no ExecuTorch, no NDK build needed
    implementation(libs.pytorch.android.lite)
    implementation(libs.pytorch.torchvision)

    debugImplementation(libs.compose.ui.tooling)
    testImplementation(libs.junit)
}
