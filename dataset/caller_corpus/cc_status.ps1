$s = Get-Content D:\t2a\caller_corpus\run\stats.jsonl -ErrorAction SilentlyContinue
"done files: $($s.Count)"
Select-String -Path D:\t2a\caller_corpus\run\prep.out -Pattern '^(DONE|FAIL|PREP_DONE)' -ErrorAction SilentlyContinue | Select-Object -Last 6 | ForEach-Object { $_.Line.Substring(0, [Math]::Min(200, $_.Line.Length)) }
"free GB: $([math]::Round((Get-PSDrive D).Free/1GB,1))"
