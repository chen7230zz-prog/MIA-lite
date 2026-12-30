param([Parameter(Mandatory = $true)][string]$Dest)

$ErrorActionPreference = "Stop"
$exe = Join-Path $Dest "MIA-lite.exe"
$desktop = [Environment]::GetFolderPath("Desktop")
$programs = [Environment]::GetFolderPath("Programs")
$shell = New-Object -ComObject WScript.Shell

foreach ($folder in @($desktop, $programs)) {
    $link = Join-Path $folder "MIA-lite.lnk"
    $shortcut = $shell.CreateShortcut($link)
    $shortcut.TargetPath = $exe
    $shortcut.WorkingDirectory = $Dest
    $shortcut.IconLocation = "$exe,0"
    $shortcut.Description = "MIA-lite"
    $shortcut.Save()
}

$uninstall = @'
@echo off
setlocal
set "DEST=%LOCALAPPDATA%\Programs\MIA-lite"
taskkill /IM MIA-lite.exe /F >nul 2>nul
del /F /Q "%USERPROFILE%\Desktop\MIA-lite.lnk" >nul 2>nul
del /F /Q "%APPDATA%\Microsoft\Windows\Start Menu\Programs\MIA-lite.lnk" >nul 2>nul
reg delete "HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\MIA-lite" /F >nul 2>nul
start "" cmd /c "ping -n 2 127.0.0.1 >nul & rmdir /S /Q \"%DEST%\""
exit /b 0
'@
$uninstallPath = Join-Path $Dest "uninstall.bat"
[System.IO.File]::WriteAllText($uninstallPath, $uninstall, [System.Text.Encoding]::ASCII)

$key = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\MIA-lite"
New-Item -Path $key -Force | Out-Null
Set-ItemProperty -Path $key -Name "DisplayName" -Value "MIA-lite"
Set-ItemProperty -Path $key -Name "DisplayVersion" -Value "1.1.0"
Set-ItemProperty -Path $key -Name "Publisher" -Value "MIA-lite"
Set-ItemProperty -Path $key -Name "InstallLocation" -Value $Dest
Set-ItemProperty -Path $key -Name "DisplayIcon" -Value "$exe,0"
Set-ItemProperty -Path $key -Name "UninstallString" -Value ('"' + $uninstallPath + '"')
Set-ItemProperty -Path $key -Name "NoModify" -Value 1 -Type DWord
Set-ItemProperty -Path $key -Name "NoRepair" -Value 1 -Type DWord
