# Starts the multi-server version. Needs Docker running. Stop it with: docker compose --profile watch --profile meet down
# -Meet also starts the meeting bot. Its first build downloads several GB and takes a while.
param([switch]$Meet)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Assert-Ok([string]$what) { if ($LASTEXITCODE) { throw $what } }
function New-Secret([int]$n) { $b = New-Object byte[] $n; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b); [Convert]::ToBase64String($b).Replace('+', '-').Replace('/', '_') }
# The database keeps the password it was created with. New passwords against an old database would lock you out of it.
if (-not (Test-Path '.env') -and (docker volume ls -q --filter name=standin_db)) { throw 'This computer already has Standin data, but .env is missing here. Copy .env from the folder you used before, then run this again.' }
if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env' }
$have = Get-Content .env -Raw
$add = @()
$plain = 'STANDIN_TOKEN', 'DB_PASSWORD', 'REDIS_PASSWORD', 'GRAFANA_PASSWORD'
$keys = @('STANDIN_FILE_KEY')
if ($Meet) { $plain += 'ATTENDEE_KEY', 'ATTENDEE_SECRET', 'ATTENDEE_DB_PASSWORD', 'ATTENDEE_REDIS_PASSWORD'; $keys += 'ATTENDEE_CRED_KEY' }
foreach ($k in $plain) { if ($have -notmatch "(?m)^$k=") { $add += "$k=" + (New-Secret 32).TrimEnd('=') } }
foreach ($k in $keys) { if ($have -notmatch "(?m)^$k=") { $add += "$k=" + (New-Secret 32) } }
if ($Meet -and $have -notmatch '(?m)^ATTENDEE_URL=') { $add += 'ATTENDEE_URL=http://meet-api:8000' }
if ($add) { [IO.File]::AppendAllText("$PWD\.env", "`n# Made by cluster.ps1. Keep STANDIN_FILE_KEY safe: without it stored files cannot be read.`n" + ($add -join "`n") + "`n") }
& "$PSScriptRoot\start.ps1" -ModelOnly

if ($Meet) {
  $commit = 'edcbb5e130ef4da84c02d23c97f3092bc0a213b6'
  $src = 'vendor\attendee'
  if (-not (Test-Path "$src\MODIFIED.md")) {
    if (Test-Path $src) { Remove-Item $src -Recurse -Force }
    New-Item -ItemType Directory -Force vendor | Out-Null
    Invoke-WebRequest -UseBasicParsing "https://github.com/attendee-labs/attendee/archive/$commit.zip" -OutFile vendor\attendee.zip
    Expand-Archive vendor\attendee.zip vendor -Force
    Move-Item "vendor\attendee-$commit" $src
    Remove-Item vendor\attendee.zip
    $base = if ($env:STANDIN_HOME) { $env:STANDIN_HOME } else { Join-Path $HOME '.standin' }
    & (Join-Path $base 'venv\Scripts\python.exe') -I deploy\meet\open_bot.py $src; Assert-Ok 'Attendee has changed and could not be prepared.'
  }
  cmd /c 'docker image inspect standin-attendee >nul 2>&1'
  if ($LASTEXITCODE) { docker compose --profile meet build meet-api; Assert-Ok 'The meeting bot could not be built.' }
}
docker compose --profile watch up -d --build; Assert-Ok 'Docker could not start the cluster.'
if ($Meet) {
  # The proxy signs its own certificates. The bot gets the public half so it can check it is talking to us.
  foreach ($try in 1..20) { cmd /c 'docker compose cp proxy:/data/caddy/pki/authorities/local/root.crt deploy/meet/root.crt >nul 2>&1'; if (-not $LASTEXITCODE) { break }; Start-Sleep 1 }
  Assert-Ok 'The proxy has no certificate yet. Run this again.'
  docker compose --profile meet run --rm meet-api python manage.py migrate --noinput -v 0; Assert-Ok 'The bot database could not be set up.'
  docker compose --profile meet run --rm meet-api python setup_key.py; Assert-Ok 'The bot key could not be set up.'
  docker compose --profile watch --profile meet up -d; Assert-Ok 'The meeting bot could not start.'
}
$t = (Select-String -Path .env -Pattern '^STANDIN_TOKEN=(.+)$').Matches[0].Groups[1].Value
Write-Host "`n  Open https://localhost:8443/#token=$t`n  Your browser will warn about the certificate, because this computer issued it itself.`n  Monitoring: http://localhost:3000 (user admin, password is GRAFANA_PASSWORD in .env)`n"
