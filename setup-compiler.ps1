# Optional portable build tool. The model source and executable are pure C.
$ErrorActionPreference = 'Stop'
$toolsPath = Join-Path $PSScriptRoot 'tools'
$archivePath = Join-Path $toolsPath 'zig-0.13.0.zip'
$expectedHash = 'd859994725ef9402381e557c60bb57497215682e355204d754ee3df75ee3c158'
New-Item -ItemType Directory -Force -Path $toolsPath | Out-Null
if (-not (Test-Path -LiteralPath $archivePath)) {
    Invoke-WebRequest -Uri 'https://ziglang.org/download/0.13.0/zig-windows-x86_64-0.13.0.zip' -OutFile $archivePath
}
if ((Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
    throw 'Compiler archive checksum mismatch. Delete tools\zig-0.13.0.zip and retry.'
}
Expand-Archive -LiteralPath $archivePath -DestinationPath $toolsPath -Force
Write-Host 'Verified portable C compiler installed inside SLM\tools.'
