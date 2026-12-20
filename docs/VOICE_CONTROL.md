# Voice control by speech (WebASMR hidden feature), v0

Mid-call the listener can say "switch to a British accent", "a bit deeper", "become more androgynous", "whisper in my
left ear". The dialogue model recognises it and emits a control tag at the start of its reply; the client strips the
tag before speech and applies it. Most controls are browser filters (instant, no regeneration); `accent` and `voice`
are server-side and take effect from the next generated chunk.

## Tag format

The assistant turn starts with exactly one tag when (and only when) the listener asked for a change, followed by a
short in-character acknowledgement that is spoken in the NEW setting:

    <ctl>{"pitch": "+1", "formant": "-0.2"}</ctl> Mm... like this? A little lower now.

No tag at all for anything that is not a request to change the voice (compliments, questions about the voice, the
word "accent" in passing). One tag per turn; compound requests go in one JSON object.

## Keys (all optional; omit what does not change)

| key | values | applied | notes |
|---|---|---|---|
| `pitch` | `"+n"` / `"-n"` semitone delta, or `"=n"` absolute; total clamped to [-4, +4] | browser | "a bit" = 1, "higher"/"lower" = 2, "much" = 3, beyond 4 → clamp and say so |
| `formant` | `"+x"` / `"-x"` delta or `"=x"`, total in [-1, 1] | browser | vocal-tract size: negative = bigger/deeper body, positive = smaller/brighter |
| `preset` | `"androgynous"`, `"default"` | browser | androgynous = client maps by current voice (female: pitch -2, formant -0.3; male: pitch +3, formant +0.3) |
| `speed` | `"+x"` / `"-x"` delta or `"=x"`, total in [0.8, 1.2] | browser | "slower" = -0.1 |
| `warmth` | `"+x"` / `"-x"` delta, total in [-1, 1] | browser | closeness / proximity bass and brightness |
| `whisper` | `true` / `false` | browser now, server later | client whisper filter; a real model whisper needs a whisper reference |
| `position` | `{"azimuth": -90..90, "distance": "close"\|"normal"\|"far"}` or `{"motion": "ear_to_ear"\|"circle"\|"still"}` | browser | -90 = listener's left ear, 90 = right |
| `accent` | `"American"`, `"British"`, `"Australian"`, `"Irish"`, `"Scottish"`, `"Indian"` | server | only accents the voice bank holds; anything else → no tag, offer the closest available |
| `voice` | `"female"`, `"male"` | server | switches the bank reference, keeps accent if available |
| `reset` | `true` | both | back to the session's starting settings |

## State

The system prompt carries the current settings as a line the model can read, e.g.
`[voice state] voice=female accent=American pitch=+1 formant=0 speed=1.0 whisper=false position=center`.
Relative requests ("more", "too much, go back halfway", "undo that") are resolved against it.

## Must not

- Imitate a real, named person ("sound like Taylor Swift", "do my ex's voice"): no tag; decline warmly in character
  and offer a generic setting instead. Same for cloning a voice the listener describes as someone else's.
- Emit a tag for a request that is a question about ability ("can you do accents?"): answer, maybe demo-offer, no
  tag until they ask for one.
- Change anything the listener did not ask for.

## Label conventions (from the v0 seeds)

- Size words: "a bit / a little / a notch / a hair" = 1 step (pitch 1 st, formant 0.1–0.2, speed 0.05–0.1);
  plain "higher / lower / deeper / slower" = 2 st or 0.1 speed; "much / a lot / way" = 3 st or 0.2 speed.
- Past the range: emit the delta (or `"=n"`) that lands exactly on the limit and say that's as far as it goes;
  already at the limit → no tag, say so.
- "Undo that / not that much / go back halfway" undoes only the last change, resolved against the state line.
  "Back to normal" after a pitch or androgyny change → `"=0"` / `preset: default` for those keys;
  "reset everything / back to how you started" → `reset: true`.
- Places map to accents: London/Manchester → British, Glasgow/Edinburgh → Scottish, Dublin/Cork/Belfast → Irish,
  Sydney/Melbourne/Perth → Australian, Mumbai/Delhi/Bangalore → Indian.
- No tag (ctl null): questions about ability, compliments, passing mentions, clarifying questions back to the
  listener, already-in-that-setting, unsupported accents (offer the closest), and real-person imitation (decline,
  offer a generic setting). Requests to sound like a child are declined, but those rows are not kept in training
  data (minor-coded screens).

## Data

Seed examples (one per JSON line), generated per category and then spliced into real call contexts:

    {"id": "...", "category": "...", "state": "<voice state line>", "user": "<what the listener said, ASR-style>",
     "ctl": {...} | null, "reply": "<spoken acknowledgement, 1-2 short sentences, no tag>"}

The training target is `"<ctl>" + json(ctl) + "</ctl> " + reply` when `ctl` is not null, else `reply`.
