# CLINC150 official source

The two JSON files in this directory are unmodified copies from the official
[`clinc/oos-eval`](https://github.com/clinc/oos-eval) repository:

- `data_full.json`: 150 in-scope intents plus the original OOS splits.
- `domains.json`: the official mapping of 15 intents to each of 10 domains.

Source files:

- <https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json>
- <https://raw.githubusercontent.com/clinc/oos-eval/master/data/domains.json>

The expected SHA-256 hashes are pinned in `data/scenarios/clinc_openworld_v1.json`.
The generator reads only `train` and `oos_train`. Official validation and test splits stay
untouched and reserved for benchmark/final evaluation.
