New-Item -ItemType Directory -Force D:\t2a\caller_corpus\run | Out-Null
if (-not (Test-Path D:\t2a\caller_corpus\run\stats.jsonl)) { Copy-Item D:\t2a\caller_corpus\test\stats.jsonl D:\t2a\caller_corpus\run\stats.jsonl }
$cmd = 'cmd /c D:\t2a\venv\Scripts\python.exe D:\t2a\caller_corpus\code\prep.py --work D:\t2a\caller_corpus\run --repo aoxo/t2a-caller-corpus --relay http://127.0.0.1:18080 --procs 5 >> D:\t2a\caller_corpus\run\prep.out 2>&1'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; CurrentDirectory='D:\t2a\caller_corpus\code'}
"ret=$($r.ReturnValue) pid=$($r.ProcessId)"
