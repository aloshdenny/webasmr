$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='powershell -NoProfile -ExecutionPolicy Bypass -File D:\t2a\caller_corpus\cc_loop.ps1'; CurrentDirectory='D:\t2a\caller_corpus\code'}
"ret=$($r.ReturnValue) pid=$($r.ProcessId)"
