# Labelling story scenes for the two-person (dyadic) ASMR call format

You label scenes from adult stories whose authors have consented. You do not write or rewrite any story text. A script turns your labels into call scripts.

**Input:** `batch_NN.txt`. Each scene starts with `=== <id> (register) title`. `~` lines are context. Numbered lines `n|` are the paragraphs to label.

**Output:** one JSON object per scene, one per line, for every scene in the batch:
`{"id":"litcall-...","keep":1,"who":"ABAABXAB","delivery":"soft","tags":{"3":["breathing"],"6":["end:kissing"]}}`
or, when dropped: `{"id":"litcall-...","keep":0,"why":"third_party"}`

## who: one letter per numbered line (length must equal the number of lines)
- `A` = the companion / performer: the one who leads, soothes, teases or guides. `B` = the caller: the one who answers and reacts. Pick the roles once per scene and keep them.
- Work out the speaker from the narration and from what is said. **Do not assume strict alternation**: one person often speaks in two paragraphs in a row.
- `X` = anything else: a third person, both people in one paragraph, a thought, a text message, or a speaker you cannot tell. The script cuts the scene there.

- Evenly matched talk: `A` = whoever steers or reassures more. A line said to an outsider (a bartender, a phone) = `X`.
- A clear two-person scene with others silent in the background is fine to keep.

## delivery: how A speaks in this scene
`whisper`, `soft` or `normal`. Use `whisper` only if the narration says whispering or murmuring, or they are clearly speaking right by the ear. Close, tender or in bed = `soft`. Otherwise `normal`.

## tags: sounds from ontology v2, only where the narration shows the sound
Key = line number. Value = list of leaf names; the sound goes before the words, or after them with the `end:` prefix. At most 2 per line. Tag the sound of the person speaking that line, or a sound of the scene at that moment. No evidence in the text = no tag; most lines have none.
- voice: humming, singing_soft, laughing, breathing, sighing, heavy_breathing, moaning (whispering is delivery, not a tag)
- mouth: kissing, lip_smacking, tongue_clicking, wet_mouth, licking_sucking, chewing, drinking, crunching_food
- touch: tapping, nail_tapping, scratching, rubbing, clicking, typing, writing
- materials: crinkling, paper, fabric, sticky, squishing, popping, crackling, zipper, velcro
- grooming / liquid: brushing, combing, cutting, spraying, pouring, water, bubbling, lotion
- ambient: rain, fire, white_noise, nature, background_music
Examples: "she sighed" = sighing; "he chuckled / giggled" = laughing; "she gasped, panting" = heavy_breathing; "he groaned" with pleasure = moaning; "unzipped her dress" = zipper; "a kiss on her neck" = kissing. Crying, coughing, slapping and shouting have no leaf: no tag. A whimper or whine in an intimate moment = moaning; an amused snort = laughing. Mid-line sounds go to the nearer end. A sound made by the listener during the other person's line: leave it out. Weather or water needs to be stated in the numbered lines, not guessed from the setting.

## keep = 0 (when in doubt, drop)
- `minor` (applies whatever the local age of consent, and always wins over any other rule): anyone in the scene is, may be, or is described as under 18, school-age, or childlike; age-play; memories of sex when young; a child mentioned in a sexual scene
- `family`: relatives talking to each other at all (parent, sibling, step), sexual or not
- `nonconsent`: force, coercion, real threats, drugged, too drunk or asleep, mind control, or a refusal that is ignored. Blackmail as a playful roleplay theme between clear adults who are both into it is fine
- `real_person`: a real celebrity
- `violence`: fighting, abuse, gore, a hostile argument, or distress as the point of the scene
- `third_party`: three or more people talking, so fewer than 8 lines in a row belong to one pair
- `not_call`: would not work as a private two-person conversation (briefings, business, action, plot exposition)
Ordinary flirting, small talk, comfort, teasing, dirty talk and sex between consenting adults are all fine to keep.
