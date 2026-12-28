# Re-encodes an mp4 with the encoder built into Windows, at a chosen size and bitrate.
# Needs Windows PowerShell 5.1 (not pwsh 7):
#   powershell -File scripts\shrink_video.ps1 in.mp4 out.mp4 [-Width 1280] [-Height 720] [-Kbps 2000]
param([string]$In, [string]$Out, [int]$Width = 1280, [int]$Height = 720, [int]$Kbps = 2000)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
[void][Windows.Media.Transcoding.MediaTranscoder, Windows.Media.Transcoding, ContentType = WindowsRuntime]
[void][Windows.Media.MediaProperties.MediaEncodingProfile, Windows.Media.MediaProperties, ContentType = WindowsRuntime]
$methods = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 }
$op = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
$act = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncActionWithProgress`1' } | Select-Object -First 1
function Wait-Result($task, $type) { $t = $op.MakeGenericMethod($type).Invoke($null, @($task)); $t.Wait(); $t.Result }

$source = Wait-Result ([Windows.Storage.StorageFile]::GetFileFromPathAsync((Resolve-Path $In).Path)) ([Windows.Storage.StorageFile])
$full = [IO.Path]::GetFullPath([IO.Path]::Combine((Get-Location).Path, $Out))
[void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($full))
$folder = Wait-Result ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync([IO.Path]::GetDirectoryName($full))) ([Windows.Storage.StorageFolder])
$target = Wait-Result ($folder.CreateFileAsync([IO.Path]::GetFileName($full), [Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$profile = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::HD720p)
$profile.Audio = $null
$profile.Video.Width = $Width
$profile.Video.Height = $Height
$profile.Video.Bitrate = $Kbps * 1000
$coder = New-Object Windows.Media.Transcoding.MediaTranscoder
$ready = Wait-Result ($coder.PrepareFileTranscodeAsync($source, $target, $profile)) ([Windows.Media.Transcoding.PrepareTranscodeResult])
if (-not $ready.CanTranscode) { throw "cannot transcode: $($ready.FailureReason)" }
$act.MakeGenericMethod([double]).Invoke($null, @($ready.TranscodeAsync())).Wait()
'{0}: {1:N1} MB' -f [IO.Path]::GetFileName($full), ((Get-Item $full).Length / 1MB)
