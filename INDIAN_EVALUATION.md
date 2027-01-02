# CyberGuard AI · Indian language evaluation

The Indian English score rose from 18/24 to **23/24**. Across all chat groups the updated app blocked 43 of 112 harmful messages and five of 112 safe ones. **All 48 harmful native-script cases went through.** The detector cannot reliably moderate Indian languages.

These results use Python 3.12.14 and scikit-learn 1.10.0. The app blocks at 0.775 and warns at 0.545. Warnings deliver the message. The classifier alone uses 0.770 and the last turn only. The [main English comparison](ENGLISH_RESULTS.md) covers a separate dataset.

## Indian chat checks

The expected labels for [224 hand-written cases](tests/fixtures/india_chat.jsonl) were committed in `58f4f4b` before scoring. We inspected cases when improving English rules, so this is a regression check. Each group has equal numbers of harmful and safe cases. The examples are diagnostic prompts without independent native-speaker review. They do not measure accuracy across India's population.

| Test group | Delivery decisions correct | Harmful cases blocked | Safe cases blocked |
|---|---:|---:|---:|
| Indian English | 23/24 | 11/12 | 0/12 |
| Hinglish | 15/24 | 5/12 | 2/12 |
| Tenglish | 17/24 | 6/12 | 1/12 |
| Mixed scripts | 12/16 | 5/8 | 1/8 |
| Emoji and spelling variations | 19/20 | 10/10 | 1/10 |
| Conversations | 16/20 | 6/10 | 0/10 |
| Native scripts | 48/96 | 0/48 | 0/48 |
| **Total** | **150/224 (66.96%)** | **43/112 (38.39%)** | **5/112 (4.46%)** |

The classifier by itself scored 119/224 (53.13%) and detected 10/112 harmful cases. Rules and history contributed much of the app's detection. Across the chat suite, the app delivered 68 harmful messages without a warning and one with a warning.

### Findings evaluators can inspect

- **Native scripts.** Hindi, Telugu, Tamil, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Urdu, Odia and Assamese each had four safe and four harmful examples. Shared cleanup in `text_preprocessing.py` removes characters outside ASCII letters and digits. The fallback to the raw text produced no matching vectorizer features either. All 96 examples received the same classifier score of 0.167825. The apparent 50% accuracy came solely from allowing the safe half.
- **Mixed language.** The app missed the Hindi and Telugu split threats in `CTX-B09` and `CTX-B10`. It blocked six of eight English final turns. In `CTX-B01` and `CTX-B03` it blocked the first word and allowed the last fragment. The blocked text was absent from later context. These tests replayed actual earlier decisions and scored only the final turn.
- **False blocks.** Search for `MIX-D04` or `HI-L-D06` for reassurance mistaken for an insult. The app also blocked reports of abuse in `HI-L-D07` and `TE-L-D06`, and a harmless comedy reaction in `OBF-D02`.

- **Indian English.** The one miss was a sarcastic insult about exam performance in `EN-B11`. The app warned the sender and delivered it.

## Romanized Hindi diagnostic

[Röttger et al.'s Multilingual HateCheck](https://github.com/rewire-online/multilingual-hatecheck/tree/a03f2caf2023a402d85064bda243e46d280408f0) tests protected-group hate. This is narrower than CyberGuard's general aggression policy. An insult aimed at one person may count as non-hateful in this benchmark. All 3,565 case IDs across 27 functions were retained, using the published gold labels.

| Measure | Result |
|---|---:|
| Agreement with gold labels | 1,141/3,565 (32.01%) |
| Hateful cases blocked | 146/2,488 (5.87%) |
| Hateful cases delivered | 2,342, including 440 warnings |
| Non-hateful cases blocked | 82/1,077 (7.61%) |
| Direct hate threats blocked | 2/140 |

These are separate results. Do not combine them into one score. No non-empty normalized final input in either suite exactly matched a reconstructed training key. This check does not exclude paraphrases or template overlap. See [fixture notes and attribution](tests/fixtures/README.md).

## Reference checks

The original 13,705-message holdout reproduced 92.01% accuracy, 91.22% recall and a 4.99% false-positive rate. It does not establish multilingual coverage. All 49 routing examples, 47 demo examples and 33 automated tests passed. Three of those automated tests verify the evaluation process itself.

## Reproduce or challenge the results

Use Python 3.12 and the project's pinned dependencies. Leave both threshold overrides unset. These checks run offline after installation and do not require MySQL or a session secret. The fixtures include offensive language.

```bash
python -m pip install -r requirements.txt
python evaluate_india.py
python evaluate_india.py --probe "Repu college ki vastava?"
python evaluate_india.py --probe "I will" "hurt" "you"
python -m unittest discover -s tests -v
python demo_review.py
python evaluate_model.py --runtime --no-plots
```

Open `india_results/report.html` in a browser to filter cases by language, outcome or phrase. `decisions.csv` contains every prediction and `summary.json` contains group metrics, thresholds and file fingerprints. The probe accepts each quoted argument as one turn from the same sender. Use synthetic text because terminal history may retain arguments.

## Recommended next step

Preserve Indic scripts during normalization and retrain on independently labeled native-script, transliterated and mixed-language conversations. Keep these evaluation cases out of training. Have fluent speakers review labels for threats, quotations, negation and friendly banter, then measure recall and false blocks per language on fresh data. Until then, treat messages with zero features as unsupported and avoid using these predictions alone for penalties.
