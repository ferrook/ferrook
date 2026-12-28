# Ferrook, a UCI chess engine.
# Copyright (C) 2026 The Ferrook developers
# SPDX-License-Identifier: GPL-3.0-or-later

# Runs the memory's tests and the engine as an account that may lock pages in
# memory, as Windows gives large pages only to such accounts. This is for the
# CI's machines: it adds an account and changes the machine's list of rights.
$ErrorActionPreference = 'Stop'

# The account, and the right for it.
$password = ConvertTo-SecureString "aA1!$([guid]::NewGuid())" -AsPlainText -Force
$account = New-LocalUser -Name pages -Password $password
$credential = New-Object System.Management.Automation.PSCredential "$env:COMPUTERNAME\pages", $password
secedit /export /cfg rights.inf /areas USER_RIGHTS | Out-Null
$rights = Get-Content rights.inf | Where-Object { $_ -notmatch '^SeLockMemoryPrivilege' } | ForEach-Object {
    $_
    if ($_ -eq '[Privilege Rights]') { "SeLockMemoryPrivilege = *$($account.SID)" }
}
Set-Content rights.inf $rights -Encoding Unicode
secedit /configure /db rights.sdb /cfg rights.inf /areas USER_RIGHTS | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'the right could not be given' }

# The programs, in a folder of the account's own.
$folder = "$env:SystemDrive\large-pages"
New-Item -ItemType Directory $folder | Out-Null
icacls $folder /grant 'pages:(OI)(CI)M' | Out-Null
$tests = cargo test --locked --release -p ferrook --bins --no-run --message-format=json |
    ForEach-Object { ConvertFrom-Json $_ } |
    Where-Object { $_.executable -and $_.profile.test } |
    Select-Object -Last 1 -ExpandProperty executable
Copy-Item $tests "$folder\tests.exe"
Copy-Item target\release\ferrook.exe $folder

# What a program says when the account runs it.
function Said([string]$program, [string[]]$arguments, [string[]]$told) {
    Set-Content "$folder\told.txt" $told
    $run = @{
        FilePath = "$folder\$program"
        Credential = $credential
        WorkingDirectory = $folder
        RedirectStandardInput = "$folder\told.txt"
        RedirectStandardOutput = "$folder\said.txt"
    }
    if ($arguments) { $run.ArgumentList = $arguments }
    $process = Start-Process @run -Wait -PassThru
    if ($process.ExitCode -ne 0) { throw "$program ended with $($process.ExitCode)" }
    Get-Content "$folder\said.txt"
}

$said = Said 'tests.exe' 'memory::', '--include-ignored'
$said
if (-not ($said -match 'gets_large_ones \.\.\. ok')) { throw 'no test asked for large pages' }

$said = Said 'ferrook.exe' @() 'setoption name Hash value 256', 'isready', 'quit'
if (-not ($said -match 'hash table of 256 MiB lies in large pages')) { throw "no large pages: $said" }

# The same search as with small pages, whose speed bench.out has.
$small = Get-Content bench.out -Tail 1
$large = @(Said 'ferrook.exe' 'bench')[-1]
"with small pages: $small"
"with large pages: $large"
if ($large.Split()[0] -ne $small.Split()[0]) { throw 'the node counts differ' }
