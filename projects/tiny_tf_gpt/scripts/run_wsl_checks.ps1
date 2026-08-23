[CmdletBinding()]
param(
    [switch]$Setup
)

$ErrorActionPreference = 'Stop'
$projectPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path

# 当前项目位于 Windows 驱动器，WSL 使用默认的 /mnt/<drive> 挂载方式。
# 在 PowerShell 中转换可以避免反斜杠经过 wsl.exe 参数层时被 shell 吞掉。
if ($projectPath -notmatch '^([A-Za-z]):\\(.*)$') {
    throw '当前便捷脚本只支持 Windows 驱动器中的项目路径。'
}
$drive = $Matches[1].ToLowerInvariant()
$relativePath = $Matches[2].Replace('\', '/')
$wslProjectPath = "/mnt/$drive/$relativePath"

if ($wslProjectPath.Contains("'")) {
    throw '项目路径包含单引号，无法安全构造 WSL shell 命令。'
}

$entryScript = if ($Setup) { 'scripts/setup_wsl.sh' } else { 'scripts/run_checks.sh' }
& wsl.exe -d Ubuntu -- bash -lc "cd '$wslProjectPath' && bash '$entryScript'"
exit $LASTEXITCODE
