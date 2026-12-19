# Research-PC keep-alive, run by research_wd.sh on the Mac every few minutes. Relaunches our own jobs if they died
# before writing their done marker; never touches other processes. Prints one status line per job.
$all = Get-CimInstance Win32_Process
function Running($pat) { [bool]($all | Where-Object { $_.CommandLine -like $pat -and $_.Name -ne 'powershell.exe' }) }
$rl = 'D:\t2a\q4\wd_relaunch.txt'
function Launch($name, $cmd, $cwd) {
  $recent = @(Get-Content $rl -EA SilentlyContinue | Where-Object { $_ -like "$name *" -and ([datetime]($_.Split(' ',2)[1])) -gt (Get-Date).AddHours(-1) })
  if ($recent.Count -ge 3) { return "GAVE_UP (3 relaunches in the last hour)" }
  Add-Content $rl "$name $(Get-Date -Format s)"
  "RELAUNCHED pid " + (Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; CurrentDirectory=$cwd}).ProcessId
}
$free = [math]::Round((Get-PSDrive D).Free/1GB,1)

# 1. Qwen4 converter
$clog = 'D:\t2a\q4\convert.log'
if ((Test-Path $clog) -and (Select-String -Path $clog -Pattern 'CONVERT_DONE' -Quiet)) { $c = 'done' }
elseif (Running '*q4_convert.py*') { $c = 'running: ' + ((Get-Content $clog -Tail 1) -replace '^\S+ \S+ ','') }
else {
  $c = Launch 'convert' 'cmd /c "set HF_HOME=D:\t2a\hf&& set HF_XET_CHUNK_CACHE_SIZE_BYTES=0&& set PYTHONUTF8=1&& set HF_HUB_DISABLE_PROGRESS_BARS=1&& D:\t2a\venv-llm\Scripts\python.exe -u D:\t2a\q4\q4_convert.py >> D:\t2a\q4\convert.log 2>&1"' 'D:\t2a\q4'
}

# 2. HF move (frees D:)
$mlog = 'D:\t2a\hf_move\move.log'
if (Test-Path 'D:\t2a\q4\pause_move') { $m = 'paused' }
elseif ((Test-Path $mlog) -and (Select-String -Path $mlog -Pattern 'MOVE_DONE' -Quiet)) { $m = 'done' }
elseif (Running '*research_move.py*') { $m = 'running: ' + ((Get-Content $mlog -Tail 1) -replace '^\S+ \S+ ','') }
else {
  $m = Launch 'move' 'cmd /c D:\t2a\venv\Scripts\python.exe D:\t2a\hf_move\research_move.py >> D:\t2a\hf_move\move.out 2>&1' 'D:\t2a\hf_move'
}

# 3. optional caller-model job queue (D:\t2a\q4\job.cmd + job.done marker)
if (Test-Path 'D:\t2a\q4\job.cmd') {
  if (Test-Path 'D:\t2a\q4\job.done') { $j = 'done' }
  elseif (Running '*job.cmd*') { $j = 'running: ' + ((Get-Content 'D:\t2a\q4\job.log' -Tail 1 -EA SilentlyContinue) -replace '\s+',' ') }
  else { $j = Launch 'job' 'cmd /c D:\t2a\q4\job.cmd' 'D:\t2a\q4' }
} else { $j = 'none' }

$g = (nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) -replace '\s',''
"WD free=${free}GB gpu=$g | convert: $c | move: $m | job: $j"
