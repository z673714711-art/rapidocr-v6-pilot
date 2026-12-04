param(
    [ValidateSet('serve','analyze')][string]$Mode = 'serve',
    [string[]]$Images = @(),
    [ValidateSet('fast','layout')][string]$Profile = 'fast',
    [ValidateRange(0,12)][int]$FormulaLimit = 0,
    [int]$Port = 8768,
    [string]$Python,
    [switch]$ReuseLayout
)
$ErrorActionPreference='Stop'
if (-not $Python) {
    $Python = Get-AppxPackage 'OpenAI.CodexPrimaryRuntime*' |
        Sort-Object Version -Descending |
        ForEach-Object { Join-Path $_.InstallLocation 'dependencies/python/python.exe' } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
        Select-Object -First 1
}
if (-not $Python) { throw '请通过 -Python 指定现有的 Python 3.12。' }
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$options = @('-B','-X','utf8','-m','benchmark.local_system',$Mode)
if ($Mode -eq 'analyze') {
    if (!$Images.Count) { throw 'analyze 模式需要 -Images 参数。' }
    $options += @('--profile',$Profile,'--formula-limit',$FormulaLimit)
    if ($ReuseLayout) { $options += '--reuse-layout' }
    $options += $Images
} else {
    $options += @('--port',$Port)
}
Push-Location -LiteralPath $root
try { & $Python @options; exit $LASTEXITCODE } finally { Pop-Location }
