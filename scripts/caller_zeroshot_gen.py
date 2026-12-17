"""Zero-shot caller-line fill with aoxo/gpt-oss-20b-uncensored (vLLM). Input: inputs.jsonl, output: outputs.jsonl."""
import json, re, sys
from vllm import LLM, SamplingParams
SYS = ("Reasoning: low\n"
"You write the CALLER's side (B) of an audio roleplay phone call between two consenting adults, for a speech dataset. "
"Speaker A is a performer; their lines are fixed. Every 'B: <slot N.Ns>' is a moment where the caller speaks for about N.N seconds "
"(about 2.5 spoken words per second). Write what the caller says in each slot so it fits what A said just before and just after, "
"in a natural spoken style: short, casual, sometimes just a reaction (\"mm\", a laugh, a sigh, \"yeah...\"). Nonverbal sounds go in "
"square brackets, e.g. [laughs], [sighs], [moans], [gasps]. Match the scene's register and intimacy, including explicit content when the "
"scene is explicit. Both people are adults; never mention or imply anyone under 18, school, or family relations. "
"Output exactly one line per slot, in order, formatted 'N: text' with N starting at 1, and nothing else.")
rows = [json.loads(l) for l in open("inputs.jsonl")]
llm = LLM("aoxo/gpt-oss-20b-uncensored", max_model_len=16384, gpu_memory_utilization=0.92)
tok = llm.get_tokenizer()
prompts = []
for r in rows:
    n = r["script"].count("<slot")
    user = f"Title: {r['title']}\nThe call has {n} caller slots.\n\n{r['script']}"
    prompts.append(tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True))
outs = llm.generate(prompts, SamplingParams(temperature=0.8, top_p=0.95, max_tokens=3000))
with open("outputs.jsonl", "w") as f:
    for r, o in zip(rows, outs):
        txt = o.outputs[0].text
        final = txt.split("<|channel|>final<|message|>")[-1] if "final<|message|>" in txt else txt
        lines = {int(m.group(1)): m.group(2).strip() for m in re.finditer(r"^\s*(\d+)\s*[:.)]\s*(.+)$", final, re.M)}
        f.write(json.dumps({"id": r["id"], "register": r["register"], "n_slots": r["script"].count("<slot"), "lines": lines, "raw": txt[-4000:]}) + "\n")
print("GEN_DONE", len(rows))
