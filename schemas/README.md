# mesa-build/schemas

Domain specified schemas

## Creating a new schema

### Prerequisties

- Linux/Mac
- [uv](https://docs.astral.sh/uv/)

### Quickstart

1. Create a new schema boilerplate directory: `uvx copier copy _schema <new schema name> --trust`.

2. Answer the questions posed.

3. Run `make` in the new schema directory created to check the boilerplate.

4. Add custom content to each file.

## Reviewing a schema

A schema's `examples/` folder, where it has one, holds further examples for review beside the canonical `src/<schema>/examples/example.json`, which ships in the package.

### Review guide

1. Does the schema capture all necessary information in the target data model (e.g. Pharos's)?
2. Does the schema capture 90%+ of key information found in the reports it targets that might be of use to (a) future RWE studies or (b) labels to train vision models?
3. Do the enums:
   - offer comprehensive coverage with respect to 1 and 2?
   - offer mutual exclusivity where only a single value is allowed (i.e. they do not clash in any case where an LLM may hover between values)?
   - handle diverse cases for different cancer types, including outside of lung and breast?
4. Are there edge cases or rare cases where the schema may struggle to capture information precisely?
5. When testing with publicly available LLMs, are there specific cases where the LLM gets it wrong?

### Testing in Claude or ChatGPT (web)

1. Build the full prompt, including the schema, from the schema's directory (e.g. `oncoradschema`): `uv run python -c "from oncoradschema.prompt_builder import PromptBuilder; print(PromptBuilder().build_main_prompt())"`.
2. Paste it as the system prompt (e.g. in Claude, a Project's custom instructions).
3. In the next message, paste a synthetic report, using this step to test different cases.
4. The model returns JSON in `<output></output>` tags.

Test one report per chat, starting a fresh chat between reports, with the strongest model available.
