# LLM coding of shared reality in conversation

This repository has an LLM prompt and a small Python pipeline that code conversation transcripts for moments of **shared reality**, the feeling of being on the same wavelength as someone else. I wrote it to scale up the coding of conversations between romantic couples, which trained research assistants had been doing by hand. I validated it against expert-adjudicated human codes on conversations the prompt was never tuned on.

This is an earlier version of the coding scheme. The scheme has been revised since (see [Later versions of the scheme](#later-versions-of-the-scheme)), and the revised versions have not been validated yet.

## Coding scheme

The codes follow the generalized shared reality (SR-G) scheme of Rossignac-Milon, Bolger, Zee, Boothby and Higgins (2021, *Journal of Personality and Social Psychology*, 120(4), 882). The original scheme rates whole conversations, and this version adapts it to mark individual moments in a transcript. It has four codes, and each example below is made up.

- **Thought Similarity (TS)** is when one partner says the other voiced a thought they already had. For example, one partner asks "You know what I was going to say?", the other answers "The camping trip," and the first says "Yes, that's exactly it."
- **Explicit Agreement (EA)** is when one partner agrees with the other or shares their feeling, beyond a "yeah" that only shows they are listening. For example, one partner says "We always end up at the same diner," and the other says "We do."
- **Synchronous Speech (SS)** is when both partners say the same thing at nearly the same time. For example, one says "We never stay mad for long" while the other is saying "We always make up by dinner."
- **Co-Construct Ideas (CCI)** is when one partner finishes the other's sentence or builds their idea into something new. For example, one partner says "When the flight got canceled, we just kind of…" and the other finishes "turned it into a road trip."

Each coded moment records its first and last turn, a confidence level, any other codes the model considered, and a short rationale. The model also lists moments it considered and rejected, so its near-misses are easy to review.

## Transcripts

![Transcription pipeline: recorded audio is transcribed by WhisperX, corrected by a research assistant in Excel and ELAN, checked by one or two other research assistants, and split into turns](docs/transcription_pipeline.svg)

The couples' conversations were transcribed with WhisperX using the large-v2 model, which gives each word a time and each stretch of speech a speaker label. A research assistant then corrected the speakers and misheard words in Excel, and the same assistant fixed the start and end time of each turn in ELAN. One or two other research assistants then checked every transcript. The finished transcripts were split into turns, each with an ID, a speaker, start and end times, and its text.

## Coding pipeline

![A worked example: the first pass codes a co-construction in a made-up transcript, the gap check adds a thought similarity it missed, and each code comes back in a fixed format](docs/coding_worked_example.svg)

The figure above walks through part of the made-up [demo transcript](example/demo_affiliation.txt), and the code shown at the bottom was written for illustration rather than returned by the model. In the transcripts the model sees, laughter is shown for context but is never coded.

The [prompt](prompt/system_prompt.md) describes the study, defines the four codes, and gives decision rules for close calls, such as telling agreement apart from co-construction and deciding where a moment starts and ends. It illustrates each rule with a worked example.

The [runner](src/code_transcript.py) codes each conversation in two passes. In the first pass, the model codes the whole transcript. In the second pass, it sees the first pass's codes and looks only for moments that were missed. Second-pass codes that overlap a first-pass code are dropped.

Responses are parsed directly into a fixed [schema](src/schema.py), so every code has the same fields. A call is retried if its output doesn't parse, runs out of tokens or contains stray JSON. The prompt is identical for every call, so it is cached, and later calls read it at a fraction of the usual input price. The full corpus of 111 conversations was run through the Message Batches API, which costs half as much.

## Validation

I tuned the prompt on 10 calibration conversations and reviewed every disagreement between the model and the human codes. I then froze the prompt and ran it on 4 held-out conversations that played no part in tuning. The human codes for the held-out conversations came from two trained coders and an adjudicator, and I reviewed every disagreement with the model before scoring.

The [scoring script](src/score.py) counts a moment as found when a match with the same code covers at least half of its turns. It scores only moments that start in the first 8 minutes, which was the length of the human coding window.

Co-construction was the hardest code to get right. Its errors were mostly misses rather than mix-ups, because when the model found a co-construction the human coders had marked, it nearly always gave it the right code. Thought Similarity and Synchronous Speech did not occur in the held-out conversations, so they are not tested here. The held-out set is small, so scores shift by a few points between runs of the same prompt. The validation runs used `claude-opus-4-8`.

## Example from the couples study

The codes mark when shared reality happens in a conversation, so they can be lined up with other recordings made at the same time. In the couples study, both partners' brain activity was recorded during the conversation with fNIRS hyperscanning, and the codes were used to study how partners' brain synchrony changes around these moments.

![One couple's conversation turn by turn, next to their left TPJ synchrony around a co-construction](docs/example_conversation_synchrony.svg)

This couple's co-construction had one of the six deepest dips among 100 co-construction moments in the subset of couples with the cleanest brain data. Both partners allowed their recordings to be used in publications. The left side shows the couple's conversation, and the right side shows their synchrony in the left temporoparietal junction, a region involved in understanding other people's thoughts. Synchrony fell to its low point about five seconds before partner B picked up partner A's idea, and it rose to a peak as the two built on the idea together. Synchrony is measured in 10-second windows, read 5 seconds later to allow for the slow blood-flow response, and shown relative to the same couple at random moments.

## Examples in the prompt

The prompt used in the study illustrated its rules with short excerpts from real study transcripts. Because of ethics restrictions on sharing participant data, every example in this repository is made up, and each invented exchange makes the same point as the excerpt it replaces. The definitions and decision rules are unchanged apart from the wording of the examples. The repository includes no transcripts, human codes or model outputs from the study.

## Later versions of the scheme

After this version, I revised the scheme based on feedback from the scheme's first author and on coding two more conversation studies, one with political opponents and one with new acquaintances.

- Thought similarity or synchronous speech can now be recorded inside a co-construction, so a moment no longer has to get a single code.
- An agreement that leads straight into building on an idea is now part of the co-construction rather than a separate agreement.
- Each co-construction is marked as a completion or an extension, and the current draft records how the first speaker responds, for example by accepting, dropping or rejecting the addition.
- A co-construction now continues for as long as each turn depends on the partner's previous turn.
- Two new codes, which don't count toward the shared reality total, mark parallel personal examples and explicit statements of understanding.

The later versions need new human codes made under the revised rules before they can be validated, so only this validated version is published here.

## Running the code

The offline tests make no API calls. Coding the demo transcript makes two API calls, one per pass, plus a retry if a response doesn't parse.

```bash
pip install -r requirements.txt
python -m unittest discover tests

export ANTHROPIC_API_KEY=...
python src/code_transcript.py example/demo_affiliation.txt --out-dir output/
python src/score.py --gold example/demo_gold.csv --llm output/ --transcripts example/
```

## Files

- The [prompt](prompt/system_prompt.md) holds the coding instructions, and [pass2_addendum.md](prompt/pass2_addendum.md) holds the instructions added for the second pass.
- [schema.py](src/schema.py) defines the output format, [code_transcript.py](src/code_transcript.py) runs the two passes, and [score.py](src/score.py) computes precision, recall, F1 and detection recall against human codes.
- The [example](example/) folder has a made-up transcript and made-up human codes in the expected formats.
- The [tests](tests/) check the scoring and merging logic offline.

## Reference

Rossignac-Milon, M., Bolger, N., Zee, K. S., Boothby, E. J., & Higgins, E. T. (2021). Merged minds: Generalized shared reality in dyadic relationships. *Journal of Personality and Social Psychology, 120*(4), 882–911.

The brain data in these studies were preprocessed with [fnirs-pipeline-public](https://github.com/christinahbr/fnirs-pipeline-public).
