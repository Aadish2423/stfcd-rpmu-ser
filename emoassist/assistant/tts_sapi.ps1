param(
    [Parameter(Mandatory = $true)][string]$Ssml,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Voice = "Microsoft Zira Desktop"
)
# Renders an SSML file (with <prosody rate pitch>) to a WAV file using a built-in Windows voice.
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $installed = $synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }
    if ($installed -contains $Voice) { $synth.SelectVoice($Voice) }
    $synth.SetOutputToWaveFile($Out)
    $synth.SpeakSsml([System.IO.File]::ReadAllText($Ssml))
}
finally {
    $synth.Dispose()
}
