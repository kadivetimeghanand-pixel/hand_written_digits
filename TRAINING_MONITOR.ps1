# TRAINING MONITOR SCRIPT
# Monitors training progress and displays status

Write-Host "================================" -ForegroundColor Cyan
Write-Host "  TRAINING PROGRESS MONITOR" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host ""

# Check if models directory exists
if (Test-Path "models") {
    Write-Host "✓ Models Directory Exists" -ForegroundColor Green
    Write-Host ""
    Write-Host "Models Created:" -ForegroundColor Yellow
    $models = Get-ChildItem models\*.* -ErrorAction SilentlyContinue
    if ($models.Count -eq 0) {
        Write-Host "  (No models yet - training in progress)" -ForegroundColor Gray
    } else {
        foreach ($model in $models) {
            $sizeMB = [math]::Round($model.Length / 1MB, 2)
            $sizeKB = [math]::Round($model.Length / 1KB, 2)
            if ($sizeMB -gt 0.1) {
                Write-Host "  ✓ $($model.Name) - ${sizeMB} MB" -ForegroundColor Green
            } else {
                Write-Host "  ✓ $($model.Name) - ${sizeKB} KB" -ForegroundColor Green
            }
        }
    }
} else {
    Write-Host "✗ Models directory not found" -ForegroundColor Red
}

Write-Host ""
Write-Host "Reports Generated:" -ForegroundColor Yellow
if (Test-Path "reports") {
    $reports = Get-ChildItem reports\*.png -ErrorAction SilentlyContinue
    Write-Host "  ✓ $($reports.Count) PNG visualizations" -ForegroundColor Green
} else {
    Write-Host "  (No reports yet)" -ForegroundColor Gray
}

Write-Host ""
Write-Host "Training Status:" -ForegroundColor Yellow
Write-Host "  Check Kiro process output for live training logs" -ForegroundColor Cyan
Write-Host ""
Write-Host "Expected Models:" -ForegroundColor Yellow
Write-Host "  - cnn_model.h5 (CNN weights)" -ForegroundColor Gray
Write-Host "  - best_model.pkl (SVM fallback)" -ForegroundColor Gray
Write-Host ""
Write-Host "Expected Timeline:" -ForegroundColor Yellow
Write-Host "  - Logistic Regression: 2-3 min" -ForegroundColor Gray
Write-Host "  - KNN: 1-2 min" -ForegroundColor Gray
Write-Host "  - Random Forest: 3-4 min" -ForegroundColor Gray
Write-Host "  - SVM: 4-6 min" -ForegroundColor Gray
Write-Host "  - CNN: 8-10 min" -ForegroundColor Gray
Write-Host "  - TOTAL: 18-25 min" -ForegroundColor Cyan
Write-Host ""
Write-Host "================================" -ForegroundColor Cyan
