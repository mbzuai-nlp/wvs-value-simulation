# Pair Discussion Simulation

`run_pair_discussion.py` runs two-person WVS-grounded discussion simulations over rows from `pair_discussion_data_dict-27June2025-subset.pkl`.

The script supports three model routes:

- `gpt-4o` through the OpenAI API.
- `gemini-2.5-flash` through the Google GenAI API.
- `gemma-4-e4b` through the local Hugging Face model `google/gemma-4-E4B-it`.

It can run either with full persona details or without persona details.

## Inputs

Default input data:

```text
pair_discussion_data_dict-27June2025-subset.pkl
```

The pickle must contain:

- `all_bios2` - participant bios, values, communication styles, and optional prior discussion memory.
- `pair_assignment_df` - pair rows with `speaker1`, `speaker2`, `pair_id`, `job_cluster`, `topic`, `is_familiar`, and `n_turns`.

By default, the script also filters pairs using:

```text
/home/farah.atif/Desktop/wvs-dialog-simulation/gemini_sim/sampled_for_nopersona_sim.csv
```

Use `--all-pairs` to disable that filter.

## Credentials

Set API keys in the shell before running hosted models:

```bash
export OPENAI_API_KEY="your-openai-key"
export GEMINI_API_KEY="your-google-key"
```

`gpt-4o` uses `OPENAI_API_KEY` or `OPENAI_API_KEY_FALLBACK`.

`gemini-2.5-flash` uses `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `GOOGLE_GENAI_API_KEY`.

`gemma-4-e4b` is local and does not use an API key, but it requires the local model dependencies and a usable CUDA GPU.

## Basic Usage

Run from this directory:

```bash
cd /home/farah.atif/Desktop/value-simulation/code22
```

With full persona details:

```bash
python run_pair_discussion.py 0 100 --model gpt-4o --persona
python run_pair_discussion.py 0 100 --model gemini-2.5-flash --persona
python run_pair_discussion.py 0 100 --model gemma-4-e4b --persona
```

Without persona details:

```bash
python run_pair_discussion.py 0 100 --model gpt-4o --no-persona
python run_pair_discussion.py 0 100 --model gemini-2.5-flash --no-persona
python run_pair_discussion.py 0 100 --model gemma-4-e4b --no-persona
```

Run every pair in the selected row range:

```bash
python run_pair_discussion.py 0 100 --model gemini-2.5-flash --no-persona --all-pairs
```

Resume bios from a previous output file:

```bash
python run_pair_discussion.py 100 200 --model gpt-4o --last-run previous_output.pkl
```

Write to a custom output file:

```bash
python run_pair_discussion.py 0 100 --model gpt-4o --output outputs/run-0-100.pkl
```

## Arguments

- `start` - start row index, inclusive.
- `end` - end row index, exclusive.
- `--model` - one of `gpt-4o`, `gemini-2.5-flash`, or `gemma-4-e4b`.
- `--persona` - use full persona prompt with name, bio, familiarity, and communication style. This is the default.
- `--no-persona` - use only WVS values and discussion context.
- `--last-run` - previous output pickle; loads `all_bios2` from that file.
- `--data-dict` - custom input pickle path.
- `--output` - custom output pickle path.
- `--sampled-users` - custom CSV filter with a `user_id` column.
- `--all-pairs` - ignore sampled-user filtering.
- `--temp-gen` - generation temperature. Default: `0.7`.
- `--n-prev` - number of past discussions included in prompts. Default: `9`.
- `--step-size` - save interim outputs every N processed conversations. Default: `50`.

## Outputs

If `--output` is not provided, files are written beside the script with this pattern:

```text
pair_discussion_output_data_dict-{persona|no-persona}-{model}-{start}-{end}.pkl
```

The output pickle contains:

- `conversations` - generated conversation rows.
- `errors` - turn-level parsing or generation errors.
- `n_in_toks` - approximate input token count.
- `n_out_toks` - approximate output token count.
- `api_usage` - usage/cost summary where available.
- `all_bios2` - participant bios, including any loaded prior memory.

Interim outputs are written every `--step-size` processed conversations.

## Notes

- The current script generates pair discussions only. Conversation-level evaluation is disabled and stored as an empty string.
- Model outputs are parsed as JSON-like dictionaries and normalized with fallback values when fields are missing.
- Local Gemma may fail if CUDA is unavailable or if the installed `transformers` version is too old for the model.
