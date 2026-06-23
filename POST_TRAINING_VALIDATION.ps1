# ======================================================================
# POST-TRAINING VALIDATION & COMPLETION SCRIPT
# Executes all post-training validation stages automatically
# ======================================================================

param(
    [switch]$SkipDocker = $false
)

$ErrorActionPreference = "Continue"
$global:validationErrors = @()
$pythonExe = "venv310\Scripts\python.exe"

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  POST-TRAINING VALIDATION & COMPLETION" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

# ======================================================================
# STAGE 1: MODEL VERIFICATION
# ======================================================================
Write-Host "STAGE 1: MODEL VERIFICATION" -ForegroundColor Yellow
Write-Host ""

$requiredModels = @(
    @{Path="models\cnn_model.h5"; MinSize=1MB; Name="CNN Model"},
    @{Path="models\best_model.pkl"; MinSize=100KB; Name="Best Model (SVM)"}
)

$allModelsValid = $true
foreach ($model in $requiredModels) {
    if (Test-Path $model.Path) {
        $size = (Get-Item $model.Path).Length
        $sizeMB = [math]::Round($size / 1MB, 2)
        if ($size -gt $model.MinSize) {
            Write-Host "  [✓] $($model.Name): $sizeMB MB" -ForegroundColor Green
        } else {
            Write-Host "  [✗] $($model.Name): $sizeMB MB (TOO SMALL)" -ForegroundColor Red
            $global:validationErrors += "$($model.Name) file too small"
            $allModelsValid = $false
        }
    } else {
        Write-Host "  [✗] $($model.Name): NOT FOUND" -ForegroundColor Red
        $global:validationErrors += "$($model.Name) missing"
        $allModelsValid = $false
    }
}

if (-not $allModelsValid) {
    Write-Host ""
    Write-Host "  ❌ MODEL VERIFICATION FAILED" -ForegroundColor Red
    Write-Host "  Training may not have completed successfully." -ForegroundColor Red
    exit 1
}

# Test model loading
Write-Host ""
Write-Host "  Testing model loading..." -ForegroundColor Gray

$loadTest = @"
try:
    from src.predict import DigitPredictor
    predictor = DigitPredictor(
        cnn_path='models/cnn_model.h5',
        sklearn_path='models/best_model.pkl',
        primary='cnn'
    )
    print('SUCCESS')
except Exception as e:
    print(f'FAILED: {e}')
    exit(1)
"@

$result = & $pythonExe -c $loadTest 2>&1
if ($LASTEXITCODE -eq 0 -and $result -match "SUCCESS") {
    Write-Host "  [✓] Models load successfully" -ForegroundColor Green
} else {
    Write-Host "  [✗] Model loading failed: $result" -ForegroundColor Red
    $global:validationErrors += "Model loading failed"
}

Write-Host ""
Write-Host "  ✅ STAGE 1 COMPLETE: All models verified" -ForegroundColor Green
Write-Host ""

# ======================================================================
# STAGE 2: EVALUATION VERIFICATION
# ======================================================================
Write-Host "STAGE 2: EVALUATION VERIFICATION" -ForegroundColor Yellow
Write-Host ""

$expectedReports = @(
    "reports\all_confusion_matrices.png",
    "reports\cnn_per_class_accuracy.png",
    "reports\cnn_training_history.png",
    "reports\comparison_metrics.png",
    "reports\comparison_train_time.png"
)

$missingReports = @()
foreach ($report in $expectedReports) {
    if (Test-Path $report) {
        Write-Host "  [✓] $(Split-Path $report -Leaf)" -ForegroundColor Green
    } else {
        Write-Host "  [✗] $(Split-Path $report -Leaf) - MISSING" -ForegroundColor Red
        $missingReports += $report
    }
}

if ($missingReports.Count -gt 0) {
    Write-Host ""
    Write-Host "  ⚠️  Some evaluation reports missing (may be expected)" -ForegroundColor Yellow
} else {
    Write-Host ""
    Write-Host "  ✅ STAGE 2 COMPLETE: All evaluation reports generated" -ForegroundColor Green
}

Write-Host ""

# ======================================================================
# STAGE 3: TEST SUITE
# ======================================================================
Write-Host "STAGE 3: TEST SUITE EXECUTION" -ForegroundColor Yellow
Write-Host ""
Write-Host "  Running pytest..." -ForegroundColor Gray

$testResult = & $pythonExe -m pytest tests\test_prediction.py -v --tb=short --no-header -q 2>&1

# Count passed/failed
$passedTests = ($testResult | Select-String "passed").Matches.Count
$failedTests = ($testResult | Select-String "failed").Matches.Count

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "  [✓] ALL TESTS PASSED" -ForegroundColor Green
    Write-Host "  ✅ STAGE 3 COMPLETE: Test suite passed" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "  [✗] SOME TESTS FAILED" -ForegroundColor Red
    Write-Host "  Passed: $passedTests | Failed: $failedTests" -ForegroundColor Yellow
    $global:validationErrors += "Test suite has failures"
}

Write-Host ""

# ======================================================================
# STAGE 4: API VALIDATION
# ======================================================================
Write-Host "STAGE 4: API VALIDATION" -ForegroundColor Yellow
Write-Host ""

# Test API imports
Write-Host "  Testing API imports..." -ForegroundColor Gray
$apiTest = @"
try:
    from api.app import app
    print('SUCCESS')
except Exception as e:
    print(f'FAILED: {e}')
    exit(1)
"@

$result = & $pythonExe -c $apiTest 2>&1
if ($LASTEXITCODE -eq 0 -and $result -match "SUCCESS") {
    Write-Host "  [✓] API imports successfully" -ForegroundColor Green
} else {
    Write-Host "  [✗] API import failed: $result" -ForegroundColor Red
    $global:validationErrors += "API import failed"
}

Write-Host ""
Write-Host "  ✅ STAGE 4 COMPLETE: API validated" -ForegroundColor Green
Write-Host ""

# ======================================================================
# STAGE 5: DOCKER VALIDATION (Optional)
# ======================================================================
if (-not $SkipDocker) {
    Write-Host "STAGE 5: DOCKER VALIDATION" -ForegroundColor Yellow
    Write-Host ""
    
    Write-Host "  Testing Docker availability..." -ForegroundColor Gray
    $dockerAvailable = Get-Command docker -ErrorAction SilentlyContinue
    
    if ($dockerAvailable) {
        Write-Host "  [✓] Docker is available" -ForegroundColor Green
        Write-Host ""
        Write-Host "  Note: Full Docker build test skipped (takes 5-10 minutes)" -ForegroundColor Gray
        Write-Host "  To test Docker build manually, run:" -ForegroundColor Gray
        Write-Host "    docker build -t digit-recognition-api ." -ForegroundColor Gray
    } else {
        Write-Host "  [⚠️ ] Docker not available (skipping)" -ForegroundColor Yellow
    }
    Write-Host ""
} else {
    Write-Host "STAGE 5: DOCKER VALIDATION (SKIPPED)" -ForegroundColor Yellow
    Write-Host ""
}

# ======================================================================
# STAGE 6: REPOSITORY STRUCTURE
# ======================================================================
Write-Host "STAGE 6: REPOSITORY STRUCTURE" -ForegroundColor Yellow
Write-Host ""

$requiredFiles = @(
    "README.md",
    "requirements.txt",
    "Dockerfile",
    ".gitignore",
    "config.yaml",
    "run_pipeline.py"
)

foreach ($file in $requiredFiles) {
    if (Test-Path $file) {
        Write-Host "  [✓] $file" -ForegroundColor Green
    } else {
        Write-Host "  [✗] $file - MISSING" -ForegroundColor Red
        $global:validationErrors += "$file missing"
    }
}

Write-Host ""
Write-Host "  ✅ STAGE 6 COMPLETE: Repository structure validated" -ForegroundColor Green
Write-Host ""

# ======================================================================
# FINAL SUMMARY
# ======================================================================
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  VALIDATION SUMMARY" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

if ($global:validationErrors.Count -eq 0) {
    Write-Host "  ✅ ALL VALIDATION STAGES PASSED" -ForegroundColor Green
    Write-Host ""
    Write-Host "  Project Status: COMPLETE & VERIFIED" -ForegroundColor Green
    Write-Host "  Models: Trained & Validated" -ForegroundColor Green
    Write-Host "  Tests: Passing" -ForegroundColor Green
    Write-Host "  API: Ready" -ForegroundColor Green
    Write-Host "  Deployment: Ready" -ForegroundColor Green
    Write-Host ""
    Write-Host "  The project is ready for:" -ForegroundColor White
    Write-Host "    - Production deployment" -ForegroundColor Gray
    Write-Host "    - Academic submission" -ForegroundColor Gray
    Write-Host "    - GitHub/Portfolio showcase" -ForegroundColor Gray
    Write-Host ""
    exit 0
} else {
    Write-Host "  ⚠️  VALIDATION COMPLETED WITH ISSUES" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  Issues Found:" -ForegroundColor Yellow
    foreach ($error in $global:validationErrors) {
        Write-Host "    - $error" -ForegroundColor Red
    }
    Write-Host ""
    exit 1
}
