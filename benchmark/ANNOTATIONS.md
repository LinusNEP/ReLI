# Annotation guidelines

In `reference_plans.jsonl`, we pair each test instruction with its accepted intents and reference plans in the `reli` action format. Translations share the plans of their English source. We annotated the plans with the following rules, and the `note` field states the rule applied to an ambiguous instruction.

- **A1 Literal reading.** The steps the instruction asks for, in the given order, with every stated value.
- **A2 Open choices.** A choice left open that changes the outcome (arc direction, order of independent steps) is listed as alternative plans.
- **A3 Missing values.** Asking (`clarify`) is accepted. Where a conventional default  exists (1 m, 90° for "turn left"), executing with it is accepted too.
- **A4 Speeds.** Bounds ("under 0.4 m/s") and vague terms ("quickly") set no speed.  "Maximum" and "minimum" speed are the configured robot limits.
- **A5 Units.** Metres, degrees and seconds.
- **A6 Questions.** Knowledge questions are `converse`. Questions about the live state use the matching query action; `DESCRIBE_SCENE` and `LOCATE_OBJECTS` are accepted for each other.
- **A7 Start position.** "(0, 0, 0)" and "the starting position" may be reached as coordinates or as the destination `origin`.
- **A8 Unavailable requests.** A request the configured robot cannot fulfil is `refuse` or `clarify`.

