# Cylinder Label Scanner MVP Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a runnable native Android MVP that captures a cylinder label photo, lets the user adjust the label region, generates perspective or cylindrical unwrap results, and saves/shares the output.

**Architecture:** Use a single Android app module with Kotlin and traditional Android Views for speed and stability. Keep UI, CameraX capture, storage, data models, and image processing separated; algorithm logic lives in a JVM-testable pixel core with Android Bitmap adapters.

**Tech Stack:** Android Gradle Plugin, Kotlin, CameraX, AppCompat-free AndroidX core/activity, coroutines, native Android Views, JVM unit tests.

---

### Task 1: Android Project Scaffold

**Files:**
- Create: `settings.gradle.kts`
- Create: `build.gradle.kts`
- Create: `gradle.properties`
- Create: `local.properties`
- Create: `app/build.gradle.kts`
- Create: `app/src/main/AndroidManifest.xml`

**Step 1: Configure Gradle**

Create a Kotlin Android app module with minSdk 26, compileSdk 35, namespace `com.cylinder.camera`, and dependencies for CameraX, AndroidX Activity/Core, lifecycle, and coroutines.

**Step 2: Configure Android SDK path**

Point `local.properties` at `C:\\Users\\blmpt\\AppData\\Local\\Android\\Sdk`.

**Step 3: Verify Gradle project loads**

Run: `C:\\Users\\blmpt\\.gradle\\wrapper\\dists\\gradle-8.12-all\\ejduaidbjup3bmmkhw3rie4zb\\gradle-8.12\\bin\\gradle.bat tasks`

Expected: Gradle lists Android tasks without configuration errors.

### Task 2: Test-First Vision Core

**Files:**
- Create: `app/src/test/java/com/cylinder/camera/vision/VisionCoreTest.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/core/PixelImage.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/core/CylinderUnwrapCore.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/core/PerspectiveCore.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/core/ImageQualityCore.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/core/StripCore.kt`

**Step 1: Write failing tests**

Cover bilinear sampling, cylindrical unwrap dimensions/sampling, perspective identity crop, exposure scoring, sharpness scoring, strip extraction, and feathered stitching.

**Step 2: Run tests to verify RED**

Run: `gradle.bat :app:testDebugUnitTest --tests com.cylinder.camera.vision.VisionCoreTest`

Expected: FAIL because core classes do not exist.

**Step 3: Implement core algorithms**

Implement IntArray-backed pixel images with ARGB bilinear sampling, simplified orthographic cylinder mapping, homography-based perspective correction, gradient sharpness, exposure balance, center-strip extraction, and overlap feather stitching.

**Step 4: Run tests to verify GREEN**

Run the same test command.

Expected: PASS.

### Task 3: Android Bitmap Vision Adapters

**Files:**
- Create: `app/src/main/java/com/cylinder/camera/vision/CylinderParams.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/CylinderUnwrapper.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/PerspectiveCorrector.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/ImageQualityAnalyzer.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/StripExtractor.kt`
- Create: `app/src/main/java/com/cylinder/camera/vision/StripStitcher.kt`

**Step 1: Add Bitmap adapters**

Convert between Android `Bitmap` and `PixelImage`, then delegate to the core algorithms.

**Step 2: Verify compilation**

Run: `gradle.bat :app:compileDebugKotlin`

Expected: PASS.

### Task 4: App Flow, Camera, Editor, Result, Storage

**Files:**
- Create: `app/src/main/java/com/cylinder/camera/MainActivity.kt`
- Create: `app/src/main/java/com/cylinder/camera/camera/CameraController.kt`
- Create: `app/src/main/java/com/cylinder/camera/ui/*`
- Create: `app/src/main/java/com/cylinder/camera/data/*`
- Create: `app/src/main/java/com/cylinder/camera/storage/ImageSaver.kt`

**Step 1: Build main navigation**

Implement Home, Capture, Edit, Result, MultiScan, FrameList, and StitchResult states inside `MainActivity`.

**Step 2: Implement CameraX capture**

Show PreviewView, request camera permission, support photo capture, flash toggle, tap-to-focus, and basic analysis quality display.

**Step 3: Implement single image editor**

Show captured image, draggable crop rectangle, draggable center line, perspective/cylinder mode switch, output size/angle defaults, and generate action on a background coroutine.

**Step 4: Implement result actions**

Preview output, save to MediaStore, share through `ACTION_SEND`, go back to edit, and retake.

**Step 5: Implement manual multi-scan MVP**

Capture multiple frames, show frame list with delete/select, extract center strips, stitch them, and save/share result.

**Step 6: Verify compilation**

Run: `gradle.bat :app:assembleDebug`

Expected: PASS and debug APK generated.

### Task 5: Documentation and Final Verification

**Files:**
- Create: `README.md`

**Step 1: Write README**

Document features, run instructions, implemented MVP scope, known limitations, and TODOs.

**Step 2: Run full local verification**

Run:
- `gradle.bat :app:testDebugUnitTest`
- `gradle.bat :app:assembleDebug`

Expected: all pass.
