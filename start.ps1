# Sets up on first run, then starts the language model and the app. Ctrl+C stops both.
# -ModelOnly sets up and leaves only the language model running, for cluster.ps1.
param([switch]$ModelOnly)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# Native libraries fail to load from very long paths on Windows, so the environment lives somewhere short.
$base = if ($env:STANDIN_HOME) { $env:STANDIN_HOME } else { Join-Path $HOME '.standin' }
$py = Join-Path $base 'venv\Scripts\python.exe'
$llama = Join-Path $base 'llama\llama-server.exe'
$build = 'b13171'
$sha = '5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef'

# The stamp is written only after everything installed, so an interrupted setup is repeated, not trusted.
$stamp = Join-Path $base 'installed.txt'
$want = (Get-FileHash requirements.lock).Hash
if (-not (Test-Path $py) -or -not (Test-Path $stamp) -or (Get-Content $stamp) -ne $want) {
  New-Item -ItemType Directory -Force $base | Out-Null
  py -3.12 -m venv (Join-Path $base 'venv')
  if ($LASTEXITCODE) { throw 'Python 3.12 is needed. Get it from python.org, then run this again.' }
  $done = $false
  foreach ($try in 1..4) {
    & $py -m pip install -q --disable-pip-version-check --retries 10 --timeout 60 --require-hashes -r requirements.lock
    if (-not $LASTEXITCODE) { $done = $true; break }
    "Download interrupted, trying again ($try of 4)"
  }
  if (-not $done) { throw 'Installing Python packages failed. Check the internet connection and run this again.' }
  Set-Content $stamp $want
}
if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env' }
if ((Select-String -Path .env -Pattern '^STANDIN_OWNER=Your Name' -Quiet) -and -not [Console]::IsInputRedirected) {
  $name = (Read-Host 'Who is it sitting in for? Your first name').Trim()
  if ($name) { [IO.File]::WriteAllText("$PWD\.env", [IO.File]::ReadAllText("$PWD\.env").Replace('STANDIN_OWNER=Your Name', "STANDIN_OWNER=$name")) }
}
if (-not (Select-String -Path .env -Pattern '^LOCAL_LLM_KEY=.' -Quiet)) {
  # Containers can reach programs on this computer, the meeting bot's browser included, so the model asks for a password.
  $b = New-Object byte[] 32; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
  [IO.File]::AppendAllText("$PWD\.env", "`nLOCAL_LLM_KEY=" + [BitConverter]::ToString($b).Replace('-', '').ToLower() + "`n")
}
$llmOrder = Select-String -Path .env -Pattern '^\s*STANDIN_LLM=(\S+)' | Select-Object -First 1
$useLocal = if ($llmOrder) { $llmOrder.Matches[0].Groups[1].Value -match 'local' } else { -not (Select-String -Path .env -Pattern '^\s*STANDIN_PROFILE=pro' -Quiet) }
if ($useLocal -and -not (Test-Path $llama)) {
  $zip = Join-Path $base 'llama.zip'
  Invoke-WebRequest -UseBasicParsing "https://github.com/ggml-org/llama.cpp/releases/download/$build/llama-$build-bin-win-cpu-x64.zip" -OutFile $zip
  if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sha) { Remove-Item $zip; throw 'llama.cpp download failed its checksum.' }
  Expand-Archive $zip (Join-Path $base 'llama') -Force
  Remove-Item $zip
}
& $py scripts\get_models.py
if ($LASTEXITCODE) { throw 'Model download failed.' }

$llm = $null
$busy = Get-NetTCPConnection -LocalPort 8081 -State Listen -ErrorAction SilentlyContinue
if ($useLocal -and $busy) {
  $open = try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8081/props -TimeoutSec 5).StatusCode -eq 200 } catch { $false }
  if ($open) { throw "A language model without a password is already on port 8081 (process $($busy[0].OwningProcess)). Stop it, then run this again." }
}
if ($useLocal -and -not $busy) {
  $env:LLAMA_API_KEY = (Select-String -Path .env -Pattern '^LOCAL_LLM_KEY=(\S+)').Matches[0].Groups[1].Value  # not on the command line, where other programs could read it
  $model = Join-Path $PSScriptRoot 'models\qwen2.5-1.5b-instruct-q4_k_m.gguf'
  $llm = Start-Process $llama -ArgumentList '-m', "`"$model`"", '--host', '127.0.0.1', '--port', '8081', '-c', '8192', '-np', '1', '-t', '6' -WindowStyle Hidden -PassThru
  Remove-Item Env:LLAMA_API_KEY
  $llm.PriorityClass = 'AboveNormal'  # a video call on the same computer would otherwise starve it
}
if ($ModelOnly) { if ($llm) { "Language model running, process $($llm.Id)" }; return }
try { & $py -u -m standin } finally { if ($llm -and -not $llm.HasExited) { Stop-Process -Id $llm.Id } }
