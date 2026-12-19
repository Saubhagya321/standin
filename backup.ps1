# backup.ps1            saves the cluster's database and files to backups\<time>
# backup.ps1 -Restore X puts backups\X back, replacing what is there now
param([string]$Restore)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Invoke-Docker { docker @args; if ($LASTEXITCODE) { throw "docker $($args -join ' ') failed" } }
if ($Restore) {
  $dir = Join-Path 'backups' $Restore
  if (-not (Test-Path "$dir\db.dump")) { throw "No backup at $dir" }
  Invoke-Docker compose stop app1 app2 files
  Invoke-Docker compose cp "$dir\db.dump" db:/tmp/db.dump
  Invoke-Docker compose exec -T db pg_restore -U standin -d standin --clean --if-exists /tmp/db.dump
  Invoke-Docker run --rm -v standin_files:/v -v "${PWD}\${dir}:/b:ro" alpine sh -c 'rm -rf /v/* && tar xzf /b/files.tgz -C /v'
  Invoke-Docker compose start files app1 app2
  "Restored $Restore"
} else {
  $dir = Join-Path 'backups' (Get-Date -Format 'yyyy-MM-dd-HHmmss')
  New-Item -ItemType Directory -Force $dir | Out-Null
  Invoke-Docker compose exec -T db pg_dump -U standin -d standin -Fc -f /tmp/db.dump
  Invoke-Docker compose cp db:/tmp/db.dump "$dir\db.dump"
  Invoke-Docker run --rm -v standin_files:/v:ro -v "${PWD}\${dir}:/b" alpine tar czf /b/files.tgz -C /v .
  "Saved $dir. Stored files stay encrypted; you also need STANDIN_FILE_KEY from .env to read them."
}
