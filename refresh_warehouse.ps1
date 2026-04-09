param(
    [switch]$NoReset,
    [switch]$SkipQualityChecks,
    [switch]$SkipVerify,
    [switch]$RefreshKb,
    [switch]$RefreshApiCache,
    [int]$MaxMatches = 0
)

$scriptPath = Join-Path $PSScriptRoot "src/ingestion/refresh_pipeline.py"

if (-not (Test-Path $scriptPath)) {
    Write-Error "Pipeline script not found at $scriptPath"
    exit 1
}

$arguments = @($scriptPath)

if ($NoReset) { $arguments += "--no-reset" }
if ($SkipQualityChecks) { $arguments += "--skip-quality-checks" }
if ($SkipVerify) { $arguments += "--skip-verify" }
if ($RefreshKb) { $arguments += "--refresh-kb" }
if ($RefreshApiCache) { $arguments += "--refresh-api-cache" }
if ($MaxMatches -gt 0) {
    $arguments += "--max-matches"
    $arguments += $MaxMatches
}

python @arguments
exit $LASTEXITCODE
