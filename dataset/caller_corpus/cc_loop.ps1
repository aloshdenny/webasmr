# Re-run the (resumable) caller-corpus prep until a pass has no FAIL. Waits for any running prep first.
function Running { @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*caller_corpus\code\prep.py*' }).Count -gt 0 }
while (Running) { Start-Sleep 60 }
for ($pass = 1; $pass -le 8; $pass++) {
  $log = "D:\t2a\caller_corpus\run\prep_pass$pass.out"
  & D:\t2a\venv\Scripts\python.exe D:\t2a\caller_corpus\code\prep.py --work D:\t2a\caller_corpus\run --repo aoxo/t2a-caller-corpus --relay http://127.0.0.1:18080 --procs 5 *> $log
  $fails = (Select-String -Path $log -Pattern '^FAIL').Count
  Add-Content D:\t2a\caller_corpus\run\loop.log "$(Get-Date -Format s) pass $pass fails $fails"
  if ($fails -eq 0) { Add-Content D:\t2a\caller_corpus\run\loop.log "LOOP_DONE"; break }
  Start-Sleep 300
}
