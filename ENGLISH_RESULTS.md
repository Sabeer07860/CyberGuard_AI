# CyberGuard AI English evaluation

**The updated app made 245 fewer mistakes on 13,705 held-out messages.** It blocked 250 additional aggressive posts and five additional safe posts. The previous release was `c1bf44c`. [The first code review](REVIEW.md) documents earlier fixes to message delivery, audit records, chat context and settings.

## What changed

The previous detector averaged three binary classifiers. The new model learns a safe class and 13 abuse labels with multinomial logistic regression. [SubtypeDetector](subtype_detector.py) computes the risk as `1 − P(safe)`. Training uses the subtype labels, while inference only needs the message. A separate 11-class reporting model suggests a label for ML warnings and blocks.

The [detector](detection_engine.py) checks for threats to share private information, targeted humiliation and explicit group-directed hostility. For short, complete reports of an insult it subtracts 0.25 from the decision score. Other recognised reports get a 0.05 margin. These adjustments leave the displayed model probability unchanged.

## Holdout comparison

Each message was replayed once without earlier chat turns. WARN delivers the text. The app figures measure the decision logic, excluding the browser and database. The training samples came from social media and lack verified dialect labels. **These results cannot establish accuracy on British English or private chat.** The same test split has been reused for comparisons across project versions.

| Measure | Previous | Updated |
|---|---:|---:|
| Classifier accuracy | 90.54% | 92.13% |
| Classifier recall | 89.27% | 91.26% |
| App accuracy | 90.22% | 92.01% |
| App precision | 98.60% | 98.59% |
| App recall | 88.92% | 91.22% |
| App F1 | 93.51% | 94.76% |
| Aggressive messages blocked | 9,656 | 9,906 |
| Aggressive messages delivered | 1,203 | 953 |
| Safe messages blocked | 137 | 142 |
| Safe messages blocked as a share of 2,846 safe posts | 4.81% | 4.99% |
| Warnings delivered | 650 | 546 |

The app made 12,610 correct decisions. Because 10,859 messages were aggressive, blocking every message would score 79.23% accuracy. Inspect [the confusion matrices](reports/holdout.json) alongside the accuracy figures. Short messages remain difficult. The classifier caught 197 of 243 aggressive posts of one to three words. The separate category model achieved 92.23% accuracy on 10,854 eligible aggressive posts, with a macro F1 of 0.7866.

## How the model was chosen

1. Keep 68,522 usable messages from 68,534 packaged CSV rows after normalization, filtering and deduplication. Use seed 42 and stratify by label.
2. Reserve 13,705 test messages. Use 43,853 rows for the initial fit and 10,964 for validation. Add 57 safe and 34 aggressive examples to training only. Refit on 54,817 plus 91 examples after selection.
3. Combine binary word sequences of lengths 1–3 at weight 0.25 with character TF-IDF sequences of lengths 3–5. Weight dataset1 examples by 1.5 and messages of up to eight words by 1.5.
4. Compare eight candidates on validation data. Tune for recall under a 4% safe-message block budget and consider F1 and calibration. The table shows the exported training run. An earlier exploratory fit scored 92.36% at 0.765. The saved classifier scored 92.29% on validation at 0.770.

| Validation candidate | Cut-off | Accuracy | Recall | Safe posts blocked |
|---|---:|---:|---:|---:|
| ComplementNB | 0.990 | 85.66% | 84.45% | 9.71% |
| LogisticRegression(C=2.0,unbal) | 0.825 | 90.90% | 89.56% | 4.00% |
| LogisticRegression(C=2.0,bal) | 0.675 | 90.82% | 89.47% | 4.00% |
| CalibratedLR(C=2.0,sig) | 0.850 | 90.40% | 88.92% | 3.91% |
| CalibratedLinearSVC(C=0.5) | 0.840 | 90.78% | 89.40% | 3.95% |
| SGDLogLoss(a=1e-05) | 0.830 | 90.89% | 89.54% | 3.95% |
| SoftVote(LRu+CalLR+SVC) | 0.830 | 90.92% | 89.58% | 4.00% |
| Multinomial LR (safe + subtypes) | 0.770 | 92.29% | 91.29% | 3.87% |

The app uses a 0.775 block threshold and 0.545 warning threshold to account for the rules. The [training record](model/model_metadata.json) shows the original calibration. After refining the handling of quoted insults, a [separate validation refit](reports/runtime_recheck.json) at the same thresholds blocked 87 of 2,276 safe posts (3.82%). The 4.99% test rate exceeded the validation target. Review disputed blocks before using violations for penalties.

## Other tests

- The 24 Indian English checks improved from 18 to 23 correct. The app caught 11 of 12 harmful cases and delivered all 12 safe ones. It warned on a sarcastic personal insult. Across [224 Indian chat tests](INDIAN_EVALUATION.md), 150 decisions were correct. All 48 harmful native-script examples were delivered. The model has no useful native-script coverage in this suite.
- [English HateCheck](https://github.com/paul-rottger/hatecheck-data) focuses on protected-group hate. Personal abuse can be labelled non-hateful there. The app matched 1,498 of 3,728 labels (40.18%, previously 39.86%). False blocks fell from 303 to 281, but recall fell from 624/2,563 (24.35%) to 614/2,563 (23.96%). Two normalized inputs matched training keys. Excluding both still gave 40.18% agreement. Compare the [previous](reports/english_hatecheck_baseline.json) and [updated](reports/english_hatecheck.json) reports by function.
- The Indian examples and English HateCheck informed rule development. Treat them as diagnostics. New, independently labelled conversations would give a stronger estimate of generalization.
- All 33 automated tests, 47 demonstration cases and 49 routing checks passed. Some examples overlap. The chat tests use simulated database operations. Live MySQL, deployment load and a browser session still need separate checks.

## Reproduce the scores

Use Python 3.12, the packaged model and the pinned dependencies. Leave threshold overrides unset. Run from the project root. Only load trusted pickle files.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python demo_review.py
python evaluate_model.py --runtime --no-plots
python evaluate_india.py
python evaluate_india.py --probe "They called me an idiot"
```

Open `india_results/report.html` after the Indian checks. For the English diagnostic, save the [original CSV from Röttger et al. (2021)](https://raw.githubusercontent.com/paul-rottger/hatecheck-data/main/test_suite_cases.csv) locally and run `python evaluate_english.py /path/to/test_suite_cases.csv`. The evaluator verifies the file digest. The English CSV is external to this package.

To compare training candidates without replacing the shipped files, run the following command. Omit `--no-export` to export a new model. Omit `--skip-cv` for optional five-fold evaluation. Numerical fits can vary slightly across environments.

```bash
python train_model.py --binary-words --dataset1-weight 1.5 --skip-cv --no-export
```
