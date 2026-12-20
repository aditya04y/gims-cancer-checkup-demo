# Method: diarized Hindi interview transcript → schema-valid JSON record

## Problem

**Inputs**

- **A diarized ASR transcript.** It holds `Clinician:` / `Responder:` turns in Hindi with some English mixed in.
- **A form schema.** It lists `fields` with `type`, `values`, `pattern`, `min`/`max`, nested `children` and `show_if` conditions.

**Output**

- A flat record with exactly one key per leaf field, in schema order, that validates against the schema.
- An audit trail showing where each value came from.

**What makes the input hard.** These problems are all present in `Swarnima.docx`:

| Noise type | Example from the transcript |
|---|---|
| Speaker labels swapped on short turns | `Responder: आपका वजन केतना होगा` / `Clinician: 64` |
| Answer glued onto the clinician's turn | `…ESIC नहीं इसी में आपने आप अवेल करने हैं कोई नहीं` |
| ASR misspellings | केतना=कितना, वुखार=बुखार, तंबाको=तंबाकू, मुझे=मुंह, भार=बाहर |
| Merged or garbled numbers | DOB `35 1995` (3/5/1995), height `52` (5′2″), income `तू लेक्स` (2 lakh) |
| Garbled names | `स्वाइडे` (Swarnima), `राजवाश` (Raja Varshney) |
| Questions with no recorded answer | Most symptom questions |
| Facts that were never said aloud | Participant code, CR no., form date |

## Algorithm

```
1  LOAD        paragraphs/lines → turns (speaker, text); strip timestamps; join continuation lines;
               SPEAKER_00/01 → the speaker with the higher mean question-score becomes the clinician
2  REPAIR      Viterbi over roles {C,R}:
               emission(C) = question_score(turn), emission(R) = answer_score(turn)
               + log P(diarizer label | true role)       (label trusted 0.8)
               transitions favour C→R and R→C (0.6 / 0.8) over C→C and R→R (0.4 / 0.2)
3  SEGMENT     each clinician turn = question; following responder turns = answer;
               if none, recover a trailing "…(कोई) नहीं" from the question turn (confidence ×0.6)
4  ALIGN       for each askable field f and question q:
               score = Σ cue-phrase weights(f, q) − λ·|expected_pos(f) − pos(q)|
               subject to forbid/requires rules; argmax over q; child fields inherit the parent's question
5  EXTRACT     type-aware parsers on the answer (see below); returns value, confidence, note
6  OVERRIDE    metadata facts (registration desk, paper form header) take precedence
7  INFER       sex from address terms and grammar; child answered ⇒ parent = Y;
               tobacco/alcohol consistency; asked-but-unanswered screening items ⇒ N (configurable, flagged);
               BMI = weight/(height/100)²
8  CLEAN      show_if false ⇒ child = null / []
9  VALIDATE    compile the form schema to JSON Schema 2020-12 (enum, pattern, min/max, if/else for show_if)
               + calendar-date and BMI checks; a value that fails is nulled and logged, then re-validated
10 EMIT        record.json + record.audit.json (turns, relabels, per-field status/confidence/evidence, needs_review)
```

### Step 1–2: Diarization repair

- **question_score.** Adds points for `?`, interrogatives (क्या/कितना/किस/कहां…, fuzzy-matched so केतना still counts), second-person pronouns (आप…), a field cue word, length ≥ 6 words, and the elliptical form "और \<cue\>" ("and height?").
- **answer_score.** Adds points for mostly-digit turns, very short turns without an interrogative or cue, yes/no words, a known value term (सर्वाइकल, MBBS, नोएडा…) and first-person forms. It subtracts for second-person pronouns.
- **Result.** Viterbi picks the role sequence that best fits both the content and the diarizer's labels. On the Swarnima transcript it corrects 7 turns (21–25, 28–29).

### Step 4: Alignment

- **Normalization.** Every token is reduced to a phonetic key before matching: long vowels become short; nasalisation, nukta and halant are dropped; श/ष/स are merged, and so are व/ब and ण/न.
- **Fuzzy matching.** Keys match exactly, or by `SequenceMatcher` ratio ≥ 0.8 for tokens of 4+ characters.
- **Phrase matching.** Multi-word cues match in order, with at most one filler token between words.
- **Order prior.** Interviewers follow the paper form roughly in order. The prior settles collisions, e.g. "लंबी बिमारी" appears in both the past-medical-history question (turn 25) and the chronic-illness question (turn 46).
- **Requires/forbid rules.** `requires` keeps "family" + "cancer" separate from "family income". `forbid` keeps "वजन कम" (weight loss) away from the `weight` field.

### Step 5: Value parsers

| Field type | Parser |
|---|---|
| Y/N, boolean | Negation words take precedence over affirmations; yes/no questions with enum answers use a polarity map (शादी? हाँ → Married) |
| Enum | Value lexicon (आयुष्मान → Ayushman, गुटखा → Smokeless, बिल्कुल नहीं → Sedentary); a plain "no" maps to the field's negative value (None/No/Never) |
| Multi-select | All lexicon hits that are allowed values (सर्वाइकल → ["Cervical"]) |
| Number | Spoken-number grammar with multipliers (सौ/हज़ार/लाख/करोड़, डेढ़/ढाई); ambiguous words like तू count as numbers only before a multiplier; range checks |
| Height | Explicit ft/in; `52` → 5′2″, `5.10` → 5′10″, 3-digit values read as cm |
| DOB | dd/mm/yyyy; month names; a merged `35 1995` is split into day 3, month 5; candidates are checked against the stated age (±1 year) |
| Phone | Digit groups joined; +91/0 prefix stripped; checked against the schema pattern |
| BP | `130 by/बाय/बटा/over 86`; vitals read aloud by the clinician are taken from the clinician's own turn |
| Name | Transliteration with schwa deletion; reconciled with a filename hint when the first letter matches and similarity ≥ 0.4 |
| Address / education / occupation | Gazetteer or lexicon match, else Latin tokens (MBBS, PGJR), else transliteration |
| Duration | Number + unit (साल/महीने/हफ्ते); tobacco duration is mapped to the schema's buckets |

### Confidence and review

Each field gets a status: `extracted | inferred | derived | implicit_negative | override | hidden | unanswered | not_asked | rejected`. A field goes into `needs_review` if:

- its confidence is below 0.6, or
- it was filled by the implicit-negative rule, or
- its value was rejected, or
- it is required and missing.

## Results on Swarnima.docx

- **With `--meta`:** 51/53 fields match `swarnima_record.json` exactly. The record passes JSON-Schema validation, and so does the reference record itself.
- **`diet_pattern`:** the reference says "Predominantly vegetarian", but the diet question (turn 33) has no recorded answer. The pipeline leaves it null rather than guessing.
- **`fast_food_habit`:** the reference has null. The pipeline outputs N, because turn 33 also asks about "भार (बाहर) का खाना" (eating out) and the implicit-negative rule applies. This rule also produces the reference's `frequent_fried_processed_food = false` from the same unanswered question, so the reference is itself inconsistent here.
- **Without `--meta`:** 49/53. `participant_code` and the husband's full name (`Raja Varshney` vs ASR `राजवाश` → "Rajvash") can't be recovered from the audio.

## Extending

- **New wording or ASR variants:** add them to `lexicon.py`. No code changes are needed.
- **New form:** pass a different schema file. Fields without cues are left `not_asked` unless metadata supplies them.
- **Stricter clinical policy:** use `--no-implicit-negative` to leave unanswered questions null.
- **LLM fallback:** a natural extension point is to send only the `needs_review` fields, with their question/answer evidence from the audit, to an LLM. Its result is still checked by the same validator.
