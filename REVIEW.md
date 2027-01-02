# CyberGuard AI code review at e62a0cd

This historical review covers the first update. See [English results](ENGLISH_RESULTS.md) for the current model, thresholds and tests.

Compared with [the original main branch at a183bfe](https://github.com/Sabeer07860/CyberGuard_AI/tree/a183bfe8855940680ba7b808825d58ad4386d0e5). The comparison used the same 13,705 held-out messages and the default settings for each version.

## What changed for chat users

The updated policy caught **132 more aggressive messages** and incorrectly blocked **six more safe messages**. That reduced total errors by 126, from 1,466 to 1,340.

| Rules and model together | Original | Updated |
|---|---:|---:|
| Accuracy | 89.30% | 90.22% |
| Precision | 98.64% | 98.60% |
| Recall | 87.71% | 88.92% |
| F1 | 92.85% | 93.51% |
| Safe messages blocked | 131 of 2,846 | 137 of 2,846 |
| False-positive rate | 4.60% | 4.81% |
| Aggressive messages missed | 1,335 of 10,859 | 1,203 of 10,859 |

The replay used original message text without prior conversation history. A warning counts as delivery. The updated policy delivered 650 messages with a warning. Separate tests cover split messages and escalation.

## Findings and fixes

| Area | Finding | Change |
|---|---|---|
| Message privacy | Private delivery and conversation rooms could share a name. Browser logs included message payloads. | Separated the room names, removed payload logging and verified delivery with three connected Socket.IO clients. |
| Moderation failure | A missing or inconsistent block flag could permit delivery. | Reject malformed messages and invalid detector decisions before storing or delivering text. |
| Violation records | The transaction committed before the app checked that the placeholder could be loaded. | Check the placeholder before committing and roll back on failure. |
| Conversation context | Old messages could trigger unrelated blocks hours later. Failed sends could affect the next decision. | Use up to three prior messages from the same sender and recipient in the last 120 seconds. Bound the cache to 4,096 pairs, keep only the flag for blocked attempts and remember allowed text after insertion. |
| Detection rules | Removing all spaces caused partial word matches such as “upskill yourself.” Repeated-letter normalization broke some reporting and dictionary checks. | Require whole word boundaries while preserving detection of spaced abuse. Recognize negated safety advice, short neutral identity statements and direct threats. Keep checking for additional hostile clauses. |
| Setup and evaluation | The dependency pin disagreed with the shipped model, plotting required an undeclared package and only classifier metrics were measured at scale. | Use Python 3.12 with scikit-learn 1.10.0, include Matplotlib, remove unused dependencies and add a raw-message evaluation mode. |
| Configuration | Blank or invalid threshold overrides could crash startup or disagree with the detector. The sample session secret was accepted. | Share threshold validation, keep warning thresholds below the block threshold and reject the sample secret. |

## Training and calibration

After normalization and deduplication, 68,522 messages remained. The stratified split used seed 42. The initial fit used 43,853 rows, with 10,964 rows for validation and 13,705 for the final holdout. The trainer added 91 examples to each training partition. The final model refit included the validation partition. Classifier selection used validation metrics. The dashboard examples and hand-written regression cases do not contribute to the reported accuracy.

The original model used SGD with word and character TF-IDF. The new model uses binary word n-grams with weight 0.25 and character TF-IDF. It averages probabilities from logistic regression, calibrated balanced logistic regression and a calibrated linear SVM. Across seven candidates, the ensemble won on the validation criteria. Its classifier-only holdout accuracy rose from 89.29% to 90.54%. The secondary classifier's 11-class accuracy fell slightly from 92.55% to 92.23%.

The classifier alone selected a 0.830 block threshold. Replaying rules on validation data raised the false-positive rate to 4.13% at that threshold. The live threshold of 0.840 reduced it to 3.95%, within the project's 4% validation budget. The warning threshold is 0.665. The **4.81% holdout false-positive rate** shows why the validation budget is not a guarantee for new messages.

## Remaining risks

- The sample is 79.2% aggressive and includes social-media text. A private chat system may see a different mix. The weakest source, dataset1, had 49.3% end-to-end recall. Evaluate with representative, consented chat examples before using violation counts for account penalties.
- Neutral identity words produced false positives in manual checks. The new guard covers a narrow set of complete statements. Broader multilingual and fairness testing is still needed.
- The ensemble is larger and slower. Classifier inference averaged about 9.4 ms per message here, compared with 3.8 ms originally. These timings depend on hardware and load.
- MySQL still stores original blocked text in the audit table. Set access and retention rules for that data. Context and rate limits are process-local. Multiple workers would need shared state.
- Socket.IO tests use real in-process clients with mocked database calls. A live MySQL deployment and browser workflow were outside this verification.

## Reproduce the checks

Use a fresh Python 3.12 virtual environment. Leave threshold overrides unset for the reference results.

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python demo_review.py
    python evaluate_model.py --runtime --no-plots

The checks passed all 21 automated tests, 47 demo cases and 49 routing cases. The evaluation also reproduced the saved classifier metrics. Remove the final flag to regenerate the plots. See [README.md](README.md) for the training command and database setup.
