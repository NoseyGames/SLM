$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $exe = Join-Path $PSScriptRoot 'build\slm.exe'
    if (-not (Test-Path -LiteralPath $exe)) { throw 'Build SLM first.' }
    $testDirectory = Join-Path $PSScriptRoot 'build\verification'
    New-Item -ItemType Directory -Force -Path $testDirectory | Out-Null
    $transcriptPath = Join-Path $testDirectory 'checks.txt'
    [IO.File]::WriteAllText($transcriptPath, '')
    function Run-SLM([string[]]$SlmArgs, [int]$ExpectedExit = 0) {
        $priorPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $captured = & $exe @SlmArgs 2>&1 | Out-String
        $actualExit = $LASTEXITCODE
        $ErrorActionPreference = $priorPreference
        [IO.File]::AppendAllText($transcriptPath, "slm $($SlmArgs -join ' ')`r`n$captured`r`n")
        if ($actualExit -ne $ExpectedExit) { throw "Exit $actualExit, expected $ExpectedExit : $captured" }
        return $captured
    }
    function Reset-TestFile([string]$FileName) {
        $testFilePath = Join-Path $testDirectory $FileName
        if (Test-Path -LiteralPath $testFilePath) { Remove-Item -LiteralPath $testFilePath -Force }
        return $testFilePath
    }
    Write-Host (Run-SLM -SlmArgs @('selftest'))
    $full = Reset-TestFile 'full.bin'
    $split = Reset-TestFile 'split.bin'
    $corrupt = Reset-TestFile 'corrupt.bin'
    $common = @('--data', 'data/train.txt', '--layers', '2', '--width', '8', '--heads', '2', '--context', '8', '--batch', '2', '--eval-batches', '2', '--eval-every', '3')
    $null = Run-SLM -SlmArgs (@('train') + $common + @('--out', $full, '--steps', '6'))
    $null = Run-SLM -SlmArgs (@('train') + $common + @('--out', $split, '--steps', '3'))
    $null = Run-SLM -SlmArgs @('train', '--data', 'data/train.txt', '--resume', $split, '--out', $split, '--steps', '3', '--batch', '2', '--eval-batches', '2')
    if ((Get-FileHash -LiteralPath $full).Hash -ne (Get-FileHash -LiteralPath $split).Hash) {
        throw 'A resumed 3+3 update run differed from a continuous 6 update run.'
    }
    Write-Host 'PASS end-to-end resume: 3+3 and 6 updates produce identical checkpoint bytes.'
    $first = Run-SLM -SlmArgs @('generate', '--model', $full, '--prompt', 'SLM is', '--tokens', '40', '--seed', '42')
    $second = Run-SLM -SlmArgs @('generate', '--model', $full, '--prompt', 'SLM is', '--tokens', '40', '--seed', '42')
    if ($first -cne $second) { throw 'Generation with the same seed was not reproducible.' }
    Write-Host 'PASS deterministic seeded generation.'
    $null = Run-SLM -SlmArgs @('eval', '--model', $full, '--data', 'data/train.txt', '--eval-batches', '4')
    $null = Run-SLM -SlmArgs @('generate', '--model', $full, '--tokens', '-1') -ExpectedExit 1
    $null = Run-SLM -SlmArgs (@('train') + $common + @('--out', $full, '--steps', '1')) -ExpectedExit 1
    $wrongData = Join-Path $testDirectory 'different.txt'
    [IO.File]::WriteAllText($wrongData, ('A different dataset for a rejection check. ' * 20))
    $null = Run-SLM -SlmArgs @('train', '--data', $wrongData, '--resume', $full, '--out', $full, '--steps', '1') -ExpectedExit 1
    $bytes = [IO.File]::ReadAllBytes($full)
    $bytes[200] = $bytes[200] -bxor 1
    [IO.File]::WriteAllBytes($corrupt, $bytes)
    $corruptionResult = Run-SLM -SlmArgs @('info', '--model', $corrupt) -ExpectedExit 1
    if ($corruptionResult -notmatch 'checksum') { throw 'Corruption was not rejected by the checksum.' }
    Write-Host 'PASS held-out evaluation, invalid options, overwrite prevention, changed-corpus rejection, and corruption rejection.'
    [IO.File]::AppendAllText($transcriptPath, 'ALL CHECKS PASSED' + [Environment]::NewLine)
    Write-Host "Verification log: $transcriptPath"
} finally { Pop-Location }
