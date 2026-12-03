# Evaluation

We evaluate how well a configuration (model, prompts, action catalogue) maps multilingual instructions to robot plans with `reli eval`, using our paper metrics:

| Metric | Definition |
|---|---|
| **IPA** (instruction parsing accuracy) | The predicted plan matches a reference plan step by step, within ±0.05 (or 5 %) for numbers. |
| **IPA strict** | Every parameter must match exactly, including those the reference leaves at their defaults. |
| **TSR** (task success rate) | Both plans run in the simulator from the same start. Success means the end poses are within `robot.control.goal_tolerance_m` (0.2 m) and 15° of each other, and the same queries were answered. |
| **ART** (average response time) | Time from the instruction to the parsed plan. |

For `converse`, `clarify` and `refuse`, choosing the intent is the whole answer. For `execute`, the plan must also match the reference plan or one of its alternatives. STOP steps are ignored in the comparison, because they do not change the outcome.

## Benchmarks

| Name | Content |
|---|---|
| `paper` | 125 test instructions in 43 languages (5,375 items), with task categories G_n, W_c, Q_i, O_n and C_r |
| `sample` | 25 instructions in 12 languages, for a quick check |

The `paper` benchmark is built by [`benchmark/build_benchmark.py`](https://github.com/LinusNEP/ReLI/blob/main/benchmark/build_benchmark.py) from the reference plans and translations in [`benchmark/`](https://github.com/LinusNEP/ReLI/tree/main/benchmark). The reference plans follow the [annotation guidelines](https://github.com/LinusNEP/ReLI/blob/main/benchmark/ANNOTATIONS.md).

## Running

```bash
reli eval -c sim sample                                   # grouped by tier
reli eval -c sim paper --per-language 20 -o results.jsonl  # 20 instructions per language
reli eval -c sim paper --by category --languages en,de,sw,yo
reli eval -c sim paper --tiers LRL --by language
```

The full `paper` benchmark makes one model call per item (5,375 calls).
`--per-language N` draws a fixed random sample of N items per language.

```text
tier            n    IPA %  strict %    TSR %   ART s
HRL            21      ...       ...      ...     ...
LRL             1      ...       ...      ...     ...
VUL             1      ...       ...      ...     ...
ALL            25      ...       ...      ...     ...
```

`-o` writes one JSON line per item with the prediction and every metric, for analysis.

## Benchmark format

One JSON object per line; lines starting with `#` are comments.

```json
{"id": "sw-nav-1", "language": "sw", "tier": "LRL", "category": "navigation",
 "text": "Nenda jikoni.",
 "gold": [{"action": "GO_TO_DESTINATION", "destination": "kitchen"}],
 "start": {"x": 0, "y": 0, "yaw_deg": 0}}
{"id": "en-clarify-1", "language": "en", "tier": "HRL", "category": "conversation",
 "text": "Move forward.", "intent": "clarify"}
{"id": "en-026", "language": "en", "tier": "HRL", "category": "W_c",
 "text": "Move forward 2 meters, rotate 90 degrees with radius 1 meter, then proceed another 2 meters.",
 "gold": [{"action": "MOVE", "distance": 2}, {"action": "ARC", "radius": 1, "angle": 90, "direction": "left"},
          {"action": "MOVE", "distance": 2}],
 "alternatives": [[{"action": "MOVE", "distance": 2}, {"action": "ARC", "radius": 1, "angle": 90, "direction": "right"},
                   {"action": "MOVE", "distance": 2}]]}
```

| Field | Meaning |
|---|---|
| `text` | The instruction given to the model |
| `gold` | Reference plan, in the same action format as the model's output |
| `alternatives` | Optional: further plans that are equally correct |
| `intent` | Accepted intent (default `execute`), or a list such as `["execute", "clarify"]` |
| `language`, `tier`, `category` | Used to group the results |
| `start` | Optional start pose (default: origin) |


The `sample` benchmark ([source](https://github.com/LinusNEP/ReLI/blob/main/src/reli/benchmarks/sample.jsonl)) is the easiest place to see the format.

## Interaction logs

Every turn and every execution is appended to `runs/interactions-<time>.jsonl`: the input, the detected language, the raw model output, the parsed and expanded plan, the safety review, the response time, and the execution outcome with start and end poses.
