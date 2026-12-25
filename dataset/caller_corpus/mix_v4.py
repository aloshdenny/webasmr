import json, random, collections
rnd = random.Random(11); asmr, swb = [], []
for l in open("/mnt/d/t2a/swb/train_mix_v3.jsonl"):
    r = json.loads(l); (swb if r["id"].startswith("swb-") else asmr).append(r)
ext = [json.loads(l) for l in open("/mnt/d/t2a/swb/ext_v4_clean.jsonl")]
rnd.shuffle(swb); mix = asmr + swb[:150] + ext; rnd.shuffle(mix)
with open("/mnt/d/t2a/swb/train_mix_v4.jsonl", "w") as f:
    for r in mix: f.write(json.dumps(r, ensure_ascii=False) + "\n")
src = collections.Counter(r.get("source", "asmr" if not r["id"].startswith("swb-") else "swda") for r in mix)
print("MIX_OK", len(asmr), len(swb[:150]), len(ext), len(mix), dict(src))
