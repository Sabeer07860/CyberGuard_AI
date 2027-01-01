# Test inputs

The examples include threats, slurs, hateful speech and references to self-harm. Use them for moderation testing.

## Indian chat cases

The 224 messages and conversations in `india_chat.jsonl` were authored for this project and labeled before scoring. Each line contains one independent case. `history` lists previous turns by the same sender to the same recipient. `text` is the final message. `expected` is the desired delivery decision. A warning permits delivery.

There are 112 messages labeled BLOCK and 112 labeled DELIVER. The 12 native-language groups use eight matched situations, including disagreements, support, insults and physical threats. These small sets are diagnostic examples. The text and labels have not been independently checked by native speakers. They cannot establish language-wide accuracy.

## Hindi HateCheck

The file `hatecheck_cases_final_hindi.csv` is the original, unmodified Hindi portion of [Multilingual HateCheck](https://github.com/rewire-online/multilingual-hatecheck/tree/a03f2caf2023a402d85064bda243e46d280408f0) by Röttger et al. (2022), *Multilingual HateCheck: Functional Tests for Multilingual Hate Speech Detection Models*, Workshop on Online Abuse and Harms.

[Original CSV](https://github.com/rewire-online/multilingual-hatecheck/blob/a03f2caf2023a402d85064bda243e46d280408f0/MHC%20Final%20Cases/hatecheck_cases_final_hindi.csv) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) · [Source license](https://github.com/rewire-online/multilingual-hatecheck/blob/a03f2caf2023a402d85064bda243e46d280408f0/LICENSE)

The evaluation retains all 3,565 published case IDs across 27 functions, including 15 repeated texts and 174 cases with a majority annotation that differs from the expert gold label. It uses `label_gold` and treats a block as a positive prediction. Generated results select fields from the CSV and add predictions. HateCheck evaluates protected-group hate. Other insults can be non-hateful in HateCheck and still merit a block in chat. Keep these results separate from the chat suite.
