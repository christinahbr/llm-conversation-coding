# LLM coding of shared reality in conversation

This repository has an LLM prompt and a small Python pipeline that code conversation transcripts for moments of **shared reality**: the feeling of being on the same wavelength as someone else. I wrote it to scale up hand coding of conversations between romantic couples, where trained research assistants had been marking these moments by hand, and validated it against expert-adjudicated human codes on conversations the prompt was never tuned on.

This is an earlier version of the coding scheme. The scheme has been revised since (see [Later versions](#later-versions)), and the revised versions have not been validated yet.

## What gets coded

The codes follow the generalized shared reality (SR-G) scheme of Rossignac-Milon, Bolger, Zee, Boothby and Higgins (2021, *Journal of Personality and Social Psychology*, 120(4), 882), adapted to mark individual moments in a transcript (instances) rather than rate whole conversations.

| Code | Behavior | Made-up example |
|---|---|---|
| TS, Thought Similarity | Saying the partner voiced a thought one already had | "You know what I was going to say?" / "The camping trip." / "Yes, that's exactly it." |
| EA, Explicit Agreement | Agreeing with or sharing the partner's feeling (not just "yeah" while listening) | "We always end up at the same diner." / "We do." |
| SS, Synchronous Speech | Saying the same thing at nearly the same time | Two overlapping turns: "We never stay mad for long." / "We always make up by dinner." |
| CCI, Co-Construct Ideas | Finishing the partner's sentence, or building their idea into something new | "When the flight got canceled, we just kind of..." / "Turned it into a road trip." |

Each instance has a span (first and last turn), a confidence level, any alternative codes the model weighed, and a short rationale. The model also lists moments it considered and rejected, which makes its near-misses easy to review.

## How it works

1. **Transcript format.** Each speech turn has a unit ID, speaker, start and end time, and text. Laughter is shown inline for context but is never coded. See [example/demo_affiliation.txt](example/demo_affiliation.txt).
2. **The prompt** ([prompt/system_prompt.md](prompt/system_prompt.md)) gives the study context, the four codes, the decision rules for close calls (for example, agreement versus co-construction, and where an instance starts and ends), and worked examples.
3. **Two passes per conversation** ([src/code_transcript.py](src/code_transcript.py)). The model codes the whole transcript, then makes a second pass that sees the first pass's codes and looks only for what was missed. Second-pass codes that overlap first-pass codes are dropped.
4. **Structured output.** Responses are parsed straight into a schema ([src/schema.py](src/schema.py)), so every code has the same fields. Calls that fail to parse, run out of tokens or contain stray JSON are retried.
5. **Prompt caching.** The prompt is the same for every call, so it is cached; later calls read it at a fraction of the input price. The full corpus (111 conversations) was run through the Message Batches API at half price.

## Validation

**Process.** I tuned the prompt on 10 calibration conversations, reviewing every disagreement between the model and the human codes. I then froze the prompt and ran it on 4 held-out conversations that played no part in tuning. Every human code in the held-out set came from two trained coders and an adjudicator, and I reviewed every disagreement with the model before scoring.

**Scoring** ([src/score.py](src/score.py)). An instance counts as found when a match of the same code covers at least half of its turns. Only moments starting in the first 8 minutes are scored (the length of the human coding window).

**What the held-out check showed:**

- Co-construction is the hardest code. Its errors were mostly misses rather than mix-ups: when the model found a co-construction the human coders had marked, it nearly always gave it the right code.
- Thought Similarity and Synchronous Speech did not occur in the held-out conversations, so they are untested here.
- The held-out set is small, so scores shift by a few points between runs of the same prompt.

The validation runs used `claude-opus-4-8`.

## About the examples

The prompt used in the study illustrated its rules with short excerpts from real study transcripts. Because of ethics restrictions on sharing participant data, every example in this repository is made up: each invented exchange makes the same point as the excerpt it replaces. The definitions and decision rules are unchanged, apart from the wording of the examples themselves. No transcripts, human codes or model outputs from the study are included.

## Later versions

After this version, I revised the scheme with feedback from the scheme's first author and from coding two more conversation studies (political opponents and new acquaintances). The main changes:

- **More than one code per moment.** Thought similarity or synchronous speech can now be recorded inside a co-construction, instead of forcing one code.
- **Agreement that leads straight into building** is now part of the co-construction rather than a separate agreement.
- **Types of co-construction.** Each co-construction is marked as a completion or an extension, and the current draft records how the first speaker responds (for example, accepted, dropped or rejected).
- **Clearer boundaries.** A co-construction continues while each turn depends on the partner's previous turn.
- **New codes outside the shared reality total**, for parallel personal examples and for explicit statements of understanding.

These later versions need new human codes made under the revised rules before they can be validated, so only this validated version is published here.

## Quick start

```bash
pip install -r requirements.txt
python -m unittest discover tests            # offline checks, no API calls

export ANTHROPIC_API_KEY=...
python src/code_transcript.py example/demo_affiliation.txt --out-dir output/
python src/score.py --gold example/demo_gold.csv --llm output/ --transcripts example/
```

Coding the demo transcript makes two API calls (one per pass), plus a retry if a response doesn't parse.

## Layout

```
prompt/system_prompt.md     coding prompt (examples are made up; see above)
prompt/pass2_addendum.md    instructions added for the second, gap-check pass
src/schema.py               output schema (pydantic)
src/code_transcript.py      two-pass coding with retries and prompt caching
src/score.py                instance-level precision, recall, F1 and detection recall
example/                    a made-up transcript and gold codes in the expected formats
tests/                      offline tests of scoring and merging
```

## Citation

Rossignac-Milon, M., Bolger, N., Zee, K. S., Boothby, E. J., & Higgins, E. T. (2021). Merged minds: Generalized shared reality in dyadic relationships. *Journal of Personality and Social Psychology, 120*(4), 882–911.

See also [fnirs-pipeline-public](https://github.com/christinahbr/fnirs-pipeline-public), the brain-data preprocessing pipeline used in the same studies.
