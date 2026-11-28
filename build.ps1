param([switch]$Debug)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Force -Path build | Out-Null
    $portable = Join-Path $PSScriptRoot 'tools\zig-windows-x86_64-0.13.0\zig.exe'
    $optimization = if ($Debug) { '-O0' } else { '-O3' }
    $flags = @('-std=c11', $optimization, '-g', '-Wall', '-Wextra', '-Wpedantic', '-Werror', 'src/slm.c', '-o', 'build/slm.exe')
    if (Test-Path -LiteralPath $portable) {
        $env:ZIG_GLOBAL_CACHE_DIR = Join-Path $PSScriptRoot 'tools\zig-cache'
        $env:ZIG_LOCAL_CACHE_DIR = Join-Path $PSScriptRoot 'build\zig-cache'
        & $portable cc @flags
    } elseif (Get-Command clang -ErrorAction SilentlyContinue) {
        & clang @flags
    } elseif (Get-Command gcc -ErrorAction SilentlyContinue) {
        & gcc @flags -lm
    } elseif (Get-Command cl -ErrorAction SilentlyContinue) {
        $msvcOptimization = if ($Debug) { '/Od' } else { '/O2' }
        & cl /nologo /std:c11 $msvcOptimization /W4 /TC src/slm.c /Fe:build/slm.exe /Fo:build/slm.obj
    } else {
        throw 'No C compiler found. Run .\setup-compiler.ps1, then .\build.ps1.'
    }
    if ($LASTEXITCODE -ne 0) { throw 'C compilation failed.' }
    Write-Host 'Built build\slm.exe. Run .\build\slm.exe selftest'
} finally { Pop-Location }
