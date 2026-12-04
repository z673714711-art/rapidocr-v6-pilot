param(
    [ValidateSet('pilot-v1','pilot-v2')][string]$Dataset = 'pilot-v1',
    [int]$Port = 0,
    [string]$Python,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $Python = Get-AppxPackage 'OpenAI.CodexPrimaryRuntime*' |
        Sort-Object Version -Descending |
        ForEach-Object { Join-Path $_.InstallLocation 'dependencies/python/python.exe' } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
        Select-Object -First 1
}
if (-not $Python) {
    throw '请通过 -Python 指定本机已有的 Python 3.12 或更新版本。'
}

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$arguments = @('-B', '-X', 'utf8', '-m', 'benchmark.review', '--dataset', $Dataset)
if ($Port -gt 0) { $arguments += @('--port', $Port) }
if (-not $NoBrowser) { $arguments += '--open-browser' }
Push-Location -LiteralPath $root
try {
    & $Python @arguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
