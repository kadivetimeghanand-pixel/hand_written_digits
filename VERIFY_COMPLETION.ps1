# ======================================================================
# PROJECT COMPLETION VERIFICATION SCRIPT
# Verifies all deliverables and generates final completion report
# ======================================================================

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  PROJECT COMPLETION VERIFICATION" -ForegroundColor Cyan
Write-Host "  Handwritten Digit Recognition System" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

$global:passCount = 0
$global:failCount = 0

function Test-Item-Exists {
    param(
        [string]$Path,
        [string]$Description
    )
    
    if (Test-Path $Path) {
        Write-Host "  [✓] $Description" -ForegroundColor Green
        $global:passCount++
        return $true
    } else {
        Write-Host "  [✗] $Description" -ForegroundColor Red
        $global:failCount++
        return $false
    }
}

# ======================================================================
# 1. VERIFY TRAINED MODELS
# ======================================================================
Write-Host "1. TRAINED MODELS" -ForegroundColor Yellow
Write-Host "  Checking models directory..." -ForegroundColor Gray

$modelFiles = @(
    @{Path="models\cnn_model.h5"; Name="CNN Model (H5)"; MinSize=1MB},
    @{Path="models\best_model.pkl"; Name="Best Model (PKL)"; MinSize=100KB}
)

foreach ($model in $modelFiles) {
    if (Test-Path $model.Path) {
        $size = (Get-Item $model.Path).Length
        $sizeMB = [math]::Round($size / 1MB, 2)
        if ($size -gt $model.MinSize) {
            Write-Host "  [✓] $($model.Name): $sizeMB MB" -ForegroundColor Green
            $global:passCount++
        } else {
            Write-Host "  [✗] $($model.Name): $sizeMB MB (too small, may be corrupted)" -ForegroundColor Red
            $global:failCount++
        }
    } else {
        Write-Host "  [✗] $($model.Name): NOT FOUND" -ForegroundColor Red
        $global:failCount++
    }
}

Write-Host ""

# ======================================================================
# 2. VERIFY EDA VISUALIZATIONS
# ======================================================================
Write-Host "2. EDA VISUALIZATIONS" -ForegroundColor Yellow
Write-Host "  Checking reports directory..." -ForegroundColor Gray

$edaFiles = @(
    "eda_random_samples.png",
    "eda_class_distribution.png",
    "eda_pixel_histogram.png",
    "eda_average_digits.png",
    "eda_classwise_samples.png",
    "eda_heatmaps.png",
    "eda_variance_maps.png",
    "eda_pixel_density.png",
    "eda_correlation.png"
)

foreach ($file in $edaFiles) {
    Test-Item-Exists -Path "reports\$file" -Description $file | Out-Null
}

Write-Host ""

# ======================================================================
# 3. VERIFY MODEL COMPARISON REPORTS
# ======================================================================
Write-Host "3. MODEL COMPARISON REPORTS" -ForegroundColor Yellow
Write-Host "  Checking comparison visualizations..." -ForegroundColor Gray

$comparisonFiles = @(
    "all_confusion_matrices.png",
    "cnn_per_class_accuracy.png",
    "cnn_training_history.png",
    "comparison_inference.png",
    "comparison_metrics.png",
    "comparison_radar.png",
    "comparison_train_time.png"
)

foreach ($file in $comparisonFiles) {
    Test-Item-Exists -Path "reports\$file" -Description $file | Out-Null
}

Write-Host ""

# ======================================================================
# 4. VERIFY SOURCE CODE
# ======================================================================
Write-Host "4. SOURCE CODE MODULES" -ForegroundColor Yellow
Write-Host "  Checking src directory..." -ForegroundColor Gray

$sourceFiles = @(
    "src\data_loader.py",
    "src\preprocessing.py",
    "src\train.py",
    "src\evaluate.py",
    "src\predict.py",
    "api\app.py",
    "tests\test_prediction.py"
)

foreach ($file in $sourceFiles) {
    Test-Item-Exists -Path $file -Description $file | Out-Null
}

Write-Host ""

# ======================================================================
# 5. VERIFY INFRASTRUCTURE
# ======================================================================
Write-Host "5. INFRASTRUCTURE FILES" -ForegroundColor Yellow
Write-Host "  Checking configuration files..." -ForegroundColor Gray

$infraFiles = @(
    "Dockerfile",
    "requirements.txt",
    "config.yaml",
    "github_actions.yml",
    ".gitignore",
    "run_pipeline.py"
)

foreach ($file in $infraFiles) {
    Test-Item-Exists -Path $file -Description $file | Out-Null
}

Write-Host ""

# ======================================================================
# 6. VERIFY DOCUMENTATION
# ======================================================================
Write-Host "6. DOCUMENTATION" -ForegroundColor Yellow
Write-Host "  Checking markdown files..." -ForegroundColor Gray

$docFiles = @(
    "README.md",
    "GETTING_STARTED.md",
    "PROJECT_COMPLETION_AUDIT.md",
    "reports\EDA_Report.md",
    "reports\Model_Comparison_Report.md",
    "reports\Challenges_Report.md"
)

foreach ($file in $docFiles) {
    Test-Item-Exists -Path $file -Description $file | Out-Null
}

Write-Host ""

# ======================================================================
# 7. TEST PYTHON IMPORTS
# ======================================================================
Write-Host "7. PYTHON IMPORTS" -ForegroundColor Yellow
Write-Host "  Testing module imports..." -ForegroundColor Gray

$pythonPath = "venv310\Scripts\python.exe"

if (Test-Path $pythonPath) {
    # Test core imports
    $importTests = @(
        "import tensorflow as tf; print('TensorFlow OK')",
        "import keras; print('Keras OK')",
        "import sklearn; print('sklearn OK')",
        "import fastapi; print('FastAPI OK')",
        "from src.data_loader import load_mnist; print('data_loader OK')",
        "from src.preprocessing import preprocess_pipeline; print('preprocessing OK')",
        "from src.train import train_cnn; print('train OK')",
        "from src.predict import DigitPredictor; print('predict OK')"
    )
    
    foreach ($test in $importTests) {
        try {
            $result = & $pythonPath -c $test 2>&1
            if ($LASTEXITCODE -eq 0) {
                Write-Host "  [✓] $($result.ToString().Trim())" -ForegroundColor Green
                $global:passCount++
            } else {
                Write-Host "  [✗] Import failed: $test" -ForegroundColor Red
                $global:failCount++
            }
        } catch {
            Write-Host "  [✗] Import error: $_" -ForegroundColor Red
            $global:failCount++
        }
    }
} else {
    Write-Host "  [✗] Python environment not found" -ForegroundColor Red
    $global:failCount++
}

Write-Host ""

# ======================================================================
# 8. TEST MODEL LOADING
# ======================================================================
Write-Host "8. MODEL LOADING TEST" -ForegroundColor Yellow
Write-Host "  Testing if models can be loaded..." -ForegroundColor Gray

if ((Test-Path "models\cnn_model.h5") -and (Test-Path "models\best_model.pkl")) {
    $loadTest = @"
try:
    from src.predict import DigitPredictor
    predictor = DigitPredictor(
        cnn_path='models/cnn_model.h5',
        sklearn_path='models/best_model.pkl',
        primary='cnn'
    )
    print('Model loading: SUCCESS')
except Exception as e:
    print(f'Model loading: FAILED - {e}')
    exit(1)
"@
    
    $result = & $pythonPath -c $loadTest 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  [✓] Models load successfully" -ForegroundColor Green
        $global:passCount++
    } else {
        Write-Host "  [✗] Models failed to load: $result" -ForegroundColor Red
        $global:failCount++
    }
} else {
    Write-Host "  [⚠] Skipped (models not found)" -ForegroundColor Yellow
}

Write-Host ""

# ======================================================================
# 9. FINAL SUMMARY
# ======================================================================
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  VERIFICATION SUMMARY" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

$total = $global:passCount + $global:failCount
$percentage = if ($total -gt 0) { [math]::Round(($global:passCount / $total) * 100, 1) } else { 0 }

Write-Host "  Total Checks: $total" -ForegroundColor White
Write-Host "  Passed: $global:passCount" -ForegroundColor Green
Write-Host "  Failed: $global:failCount" -ForegroundColor Red
Write-Host "  Completion: $percentage%" -ForegroundColor $(if ($percentage -eq 100) { "Green" } elseif ($percentage -gt 80) { "Yellow" } else { "Red" })
Write-Host ""

if ($percentage -eq 100) {
    Write-Host "  ✅ PROJECT IS 100% COMPLETE!" -ForegroundColor Green
    Write-Host "  All deliverables verified successfully." -ForegroundColor Green
} elseif ($percentage -gt 90) {
    Write-Host "  ⚠️  PROJECT IS NEARLY COMPLETE ($percentage%)" -ForegroundColor Yellow
    Write-Host "  Minor items missing - review failed checks above." -ForegroundColor Yellow
} elseif ($percentage -gt 70) {
    Write-Host "  ⚠️  PROJECT IS PARTIALLY COMPLETE ($percentage%)" -ForegroundColor Yellow
    Write-Host "  Several items missing - review failed checks above." -ForegroundColor Yellow
} else {
    Write-Host "  ❌ PROJECT IS INCOMPLETE ($percentage%)" -ForegroundColor Red
    Write-Host "  Major items missing - review failed checks above." -ForegroundColor Red
}

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

# Return exit code based on completion
if ($percentage -eq 100) {
    exit 0
} else {
    exit 1
}
