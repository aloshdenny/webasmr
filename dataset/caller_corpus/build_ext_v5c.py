"""v5 external rows: non-sexual only. Sexual rows from fan fiction / character roleplay are out: character ages can't be confirmed.
Agent-labelled scenes replace the unlabelled build of the same dialogue; exact duplicates removed."""
import gzip,json,collections
rd=lambda f:[json.loads(l) for l in (gzip.open(f,'rt') if f.endswith('gz') else open(f))]
A=rd('calls_w1.jsonl'); B=rd('ext_v5b_clean.jsonl.gz')
seen_ref={v['ref'].strip().lower() for r in A for v in r['refs'].values() if len(v['ref'].split())>=5}
out,seen,st=[],set(),collections.Counter()
for r in A+B:
    if r['register']!='sfw': st['sexual_out:'+r['source']]+=1; continue
    if r['source']=='litconsent' and any(v['ref'].strip().lower() in seen_ref for v in r['refs'].values()): st['relabelled']+=1; continue
    k=r['messages'][1]['content']+json.dumps(r['refs'],sort_keys=True)
    if k in seen: st['dup']+=1; continue
    seen.add(k); out.append(r)
with gzip.open('ext_v5c.jsonl.gz','wt') as f:
    for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print(len(out),dict(st)); print(collections.Counter(r['source'] for r in out)); print(collections.Counter(v['kind'] for r in out for v in r['refs'].values()))
