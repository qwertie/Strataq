# Builds Strataq's Windows CUDA release engines or picture reader in CI with ccache.
# Usage:
#   pwsh -File ci/scripts/build-engines-windows.ps1 -Phase engines
#   pwsh -File ci/scripts/build-engines-windows.ps1 -Phase vision
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('engines', 'vision')]
    [string]$Phase
)

$ErrorActionPreference = 'Stop'
$build = 'engine\build\cuda-release'
$visionBin = 'strata-vision.exe'

$env:STRATAQ_BACKEND = 'cuda'
$env:STRATAQ_PORTABLE = 'ON'
$env:STRATAQ_CUDA_ARCH = $env:CUDA_ARCHS
$env:CMAKE_C_COMPILER_LAUNCHER = 'ccache'
$env:CMAKE_CXX_COMPILER_LAUNCHER = 'ccache'
$env:CMAKE_CUDA_COMPILER_LAUNCHER = 'ccache'

if ($Phase -eq 'engines') {
    $env:STRATAQ_SKIP_VISION = 'ON'
    & cmd /c "call Build-engine.cmd strata-qwen4 strata-ds41 strata-nemochonk strata-glimmer"
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
} elseif ($Phase -eq 'vision') {
    New-Item -ItemType Directory -Force -Path $build | Out-Null
    if ($env:VISION_CACHE_HIT -eq 'true') {
        $cached = Join-Path '.vision-cache' $visionBin
        if (-not (Test-Path $cached)) {
            throw "Missing cached binary: $cached"
        }
        Write-Host "Restoring cached picture reader into $build"
        Copy-Item -Force $cached (Join-Path $build $visionBin)
    } else {
        $env:STRATAQ_SKIP_VISION = ''
        & cmd /c "call Build-engine.cmd strata-vision"
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
        $built = Join-Path $build $visionBin
        if (-not (Test-Path $built)) {
            throw "Picture reader build did not produce $built"
        }
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue '.vision-cache'
        New-Item -ItemType Directory -Force -Path '.vision-cache' | Out-Null
        Copy-Item -Force $built (Join-Path '.vision-cache' $visionBin)
    }
}
