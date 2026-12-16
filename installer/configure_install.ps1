param(
    [Parameter(Mandatory=$true)][string]$InstallDir,
    [Parameter(Mandatory=$true)][string]$ModelsRoot
)

$ErrorActionPreference = "Stop"
$cfgDir = Join-Path $InstallDir "config"
$cfgPath = Join-Path $cfgDir "settings.yaml"
$exPath = Join-Path $cfgDir "settings.example.yaml"

if (-not (Test-Path $cfgPath) -and (Test-Path $exPath)) {
    Copy-Item $exPath $cfgPath -Force
}

if (Test-Path $cfgPath) {
    $content = Get-Content $cfgPath -Raw -Encoding UTF8
    $escaped = $ModelsRoot.TrimEnd('\')
    if ($content -match '(?m)^\s*models_root:\s*.*$') {
        $content = [regex]::Replace($content, '(?m)^(\s*models_root:\s*).*$', "`$1$escaped")
    } else {
        $content += "`nmodels:`n  models_root: $escaped`n"
    }
    Set-Content -Path $cfgPath -Value $content -Encoding UTF8
}

New-Item -ItemType Directory -Force -Path $ModelsRoot | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $ModelsRoot "voices") | Out-Null
