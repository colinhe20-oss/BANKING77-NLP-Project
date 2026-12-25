[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$Name,[Parameter(Mandatory=$true)][string[]]$Arguments)
$ErrorActionPreference='Stop'
if($Name -notmatch '^[a-zA-Z0-9_-]+$'){throw 'Invalid run name'}
if($Arguments | Where-Object {$_ -notmatch '^[a-zA-Z0-9:._/=-]+$'}){throw 'Use simple arguments'}
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
$exe=(Resolve-Path -LiteralPath (Join-Path $root '.venv\Scripts\python.exe')).ProviderPath
$env:PYTHONUTF8='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TOKENIZERS_PARALLELISM='false'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_HOME=(Join-Path $root '.cache\huggingface')
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
$stem=Join-Path $root "logs\$Name"
foreach($suffix in @('.log','.err','.meta.json')) { if(Test-Path -LiteralPath "$stem$suffix"){throw "Run name already exists $Name"} }
$task=Start-Process -FilePath $exe -ArgumentList (@('-B','-u')+$Arguments) -WorkingDirectory $root -RedirectStandardOutput "$stem.log" -RedirectStandardError "$stem.err" -PassThru -WindowStyle Hidden
[ordered]@{started=(Get-Date -Format o);pid=$task.Id;command=(('python -B -u ')+($Arguments -join ' '));host=$env:COMPUTERNAME} | ConvertTo-Json | Set-Content -LiteralPath "$stem.meta.json" -Encoding utf8NoBOM
Get-Content -LiteralPath "$stem.meta.json"
