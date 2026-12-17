import io, json, glob, collections, random, zstandard
from pathlib import Path
T=collections.defaultdict(list)
for p in sorted(glob.glob(str(Path.home()/"t2a_local/caller_corpus/data/*/*.jsonl.zst"))):
    with open(p,"rb") as f:
        for l in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f),encoding="utf-8"):
            if not l.strip(): continue
            r=json.loads(l)
            if r.get("n_speakers",0)<2: continue
            T[(r["file"],r["unit"])].append(r)
def text(ws):
    turns,sp=[],[]
    for w in ws:
        for t in w["turns"]:
            s=w["speakers"][t["s"]]; turns.append((s," ".join(t["t"].split())))
    c=collections.Counter(); [c.update({s:len(x)}) for s,x in turns]
    top=[s for s,_ in c.most_common(2)]; b=top[1] if len(top)>1 else top[0]
    return "\n".join(("B: " if s==b else "A: ")+x for s,x in turns)
big=sorted(k for k,ws in T.items() if sum(len(t["t"]) for w in ws for t in w["turns"])>=500_000)
random.Random(0).shuffle(big)
# at most 2 threads per source file, 16 threads
per=collections.Counter(); pick=[]
for k in big:
    if per[k[0]]<2: pick.append(k); per[k[0]]+=1
    if len(pick)==16: break
docs=[]
for k in pick:
    s=text(T[k]); docs.append({"key":list(k),"text":s[-500_000:]})
with open("docs.jsonl","w") as f:
    for d in docs: f.write(json.dumps(d)+"\n")
json.dump([d["key"] for d in docs], open("heldout_threads.json","w"))
print(len(docs), [len(d["text"]) for d in docs][:5])
