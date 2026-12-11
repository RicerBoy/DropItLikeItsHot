# Copy of this source-only wrapper is placed in the experimental play folder by deployment.
[CmdletBinding()]
param([switch]$Original, [switch]$SeriesX, [switch]$ValidateOnly)
$ErrorActionPreference = 'Stop'
$play = $PSScriptRoot
$manifest = Get-Content -LiteralPath (Join-Path $play 'experimental-install.json') -Raw | ConvertFrom-Json
$title = $manifest.title
$exe = Join-Path $play 'bin\larp.exe'
if (!(Test-Path -LiteralPath $title) -or !(Test-Path -LiteralPath $exe)) { throw 'Experimental executable or configured game title is missing.' }
if (Get-Process larp -ErrorAction SilentlyContinue) { throw 'Close the running game first.' }
# Do not inherit experimental/debug/rendering overrides from a developer shell.
Get-ChildItem Env:LARP_* | ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
$env:LARP_CACHE_DIR = Join-Path $play 'cache'
$env:LARP_DATA_DIR = Join-Path $play 'data'
$env:LARP_DLSS_PATH = Join-Path $play 'bin\dlss'
$env:LARP_FSR_PATH = Join-Path $play 'bin\fsr'
if (!$Original) {
    $env:LARP_PC_ENHANCED_INPUT = '1'
    # Saved button_prompts=keys must not silently bypass the live contextual hook.
    $env:LARP_PROMPTS = 'auto'
    $env:LARP_PROMPTS_LIVE = '1'
    $env:LARP_CONTROLS_INI = Join-Path $play 'pc-enhanced-controls.ini'
} else { $env:LARP_CONTROLS_INI = Join-Path $play 'controls.ini' }
$options = @{ frame_rate = '60'; stream_budget = 'default' }
$ini = Join-Path $play 'options.ini'
if (Test-Path -LiteralPath $ini) {
    foreach ($line in Get-Content -LiteralPath $ini) {
        $code = ($line -replace '[;#].*$', '').Trim()
        if (!$code) { continue }
        $key, $value = $code -split '=', 2 | ForEach-Object { $_.Trim().ToLowerInvariant() }
        if (!$options.ContainsKey($key) -or !$value) { throw 'Unrecognised options.ini setting.' }
        $options[$key] = $value
    }
}
if ($options.frame_rate -notmatch '^(30|40|60|72|90|100|120|144|165|180|240|300)$') { throw 'Invalid frame rate.' }
if ($options.stream_budget -notmatch '^(default|[1-9][0-9]{0,6})$') { throw 'Invalid stream budget.' }
$env:LARP_FRAME_RATE = $options.frame_rate
$arguments = @('run', ('"' + $title + '"'), '--execute', '--console', $(if ($SeriesX) { 'series-x' } else { 'series-s' }))
if ($options.stream_budget -ne 'default') { $arguments += @('--stream-budget', $options.stream_budget) }
$arguments += @('--', '-skipToIIS')
if ($ValidateOnly) { [pscustomobject]@{ Executable = $exe; Title = $title; Arguments = $arguments; Enhanced = !$Original }; return }
New-Item -ItemType Directory -Path (Join-Path $play 'logs') -Force | Out-Null
$log = Join-Path $play ('logs\pc-input-' + [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss') + '.log')
$process = Start-Process -FilePath $exe -WorkingDirectory $play -ArgumentList $arguments -PassThru -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err"
Write-Output "Started experimental game ($($process.Id)); log: $log"
