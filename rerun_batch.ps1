# microHAR re-run batch — full main-paper scope (28 models total)
# Run AFTER the test run (tinier_tf_paa_lite_f2) completes successfully.
# Each model: 5-fold subject-grouped CV via run.py; results overwrite prior rows
# in results.csv automatically.

$ErrorActionPreference = "Continue"  # don't stop on a single failure
$python = ".venv/Scripts/python.exe"
$logDir = "results/rerun_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Ordered smallest-to-largest by param count for fail-fast feedback.
# tinier_tf_paa_lite_f2 is skipped — covered by the test run.
$models = @(
    "tinier_tf_paa_lite_min",      # 3.4K
    "tinier_tf_paa_lite_b2f2",     # 3.4K
    "tinier_tf_paa_lite_b3f2",     # 3.4K
    "tinier_tf_paa_lite_b2",       # 4.2K
    "tinier_tf_paa_lite_k3",       # 4.4K
    "tinier_tf_paa_lite",          # 4.5K
    "tinier_tf_paa_fat",           # 7.9K
    "tinier_tf_paa",               # 9.5K
    "tinierhar",                   # 9.6K
    "tinier_tf",                   # 9.8K
    "microbi_convlstm",            # 10.5K
    "tinier_tf_paa_fat32",         # 12.4K
    "conv_mlp",                    # 18.7K
    "conv_bilstm",                 # 19.6K
    "conv_bilstm_attn",            # 19.7K
    "conv_bigru",                  # 19.7K
    "conv_transformer",            # 21.0K
    "crcr",                        # 21.1K
    "crrc",                        # 21.1K
    "tinyhar_gru",                 # 21.4K
    "harmamba",                    # 36.8K
    "mlp_har",                     # 45.4K
    "tcn",                         # 206.8K
    "mobilenet",                   # 207.2K
    "xtinyhar",                    # 285.8K
    "mlp_mixer",                   # 421.7K
    "deepconvlstm"                 # 556.4K
)

$startBatch = Get-Date
$i = 0
foreach ($model in $models) {
    $i++
    $startModel = Get-Date
    Write-Host ""
    Write-Host "===================================================================="
    Write-Host "[$i/$($models.Count)] $model  (batch elapsed: $((Get-Date) - $startBatch))"
    Write-Host "===================================================================="
    $logFile = "$logDir/$model.log"
    & $python run.py --model $model --dataset uci_har 2>&1 | Tee-Object -FilePath $logFile
    $exitCode = $LASTEXITCODE
    $elapsed = (Get-Date) - $startModel
    if ($exitCode -eq 0) {
        Write-Host "[OK] $model finished in $elapsed"
    } else {
        Write-Host "[FAIL exit=$exitCode] $model after $elapsed -- continuing"
    }
}

$totalElapsed = (Get-Date) - $startBatch
Write-Host ""
Write-Host "===================================================================="
Write-Host "Batch complete. Total elapsed: $totalElapsed"
Write-Host "Per-model logs: $logDir/"
Write-Host "Updated results: results/results.csv"
Write-Host "===================================================================="
