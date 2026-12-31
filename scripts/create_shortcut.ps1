# Create a silent Desktop shortcut to launch Mvoice without a console window
$ProjectDir = Split-Path -Parent $PSScriptRoot
$PythonW = Join-Path $ProjectDir ".venv\Scripts\pythonw.exe"
$MainPy = Join-Path $ProjectDir "main.py"
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "Mvoice 变声器.lnk"

if (-not (Test-Path $PythonW)) {
    Write-Error "未找到虚拟环境 $PythonW，请先创建 .venv。"
    exit 1
}

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $PythonW
$Shortcut.Arguments = "`"$MainPy`""
$Shortcut.WorkingDirectory = $ProjectDir
$Shortcut.Description = "Mvoice 本地实时 AI + DSP 变声器"
$Shortcut.Save()

Write-Host "桌面快捷方式已创建：$ShortcutPath"
