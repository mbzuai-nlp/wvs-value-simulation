# Value Simulation

This repository contains scripts, notebooks, data, and generated outputs for simulating value-grounded pair discussions. The simulations use World Values Survey (WVS) value dimensions, participant biographies, communication styles, and policy/social discussion topics to generate two-person conversations with hosted or local language models.

## Project Structure

```text
.
|-- data/                 # Input pickles and sampled user CSVs
|-- simulation/           # Main pair-discussion generation code
|-- outputs/              # Generated simulation and evaluation CSV outputs
|-- Evaluation/           # Evaluation notebooks and sampling utilities
|-- dialog_analysis/      # Dialogue-act and similarity analysis notebooks/outputs
|-- new_analysis/         # Faithfulness, drift, and classification analysis notebooks
|-- utils.py              # Shared dataframe and conversation-history helpers
`-- whom.py               # Participant change/demographic summary analysis script
```

## Main Workflow

The main simulation entry point is:

```text
simulation/run_pair_discussion.py
```

It runs pair discussions for selected rows from a pickled data dictionary. The input dictionary is expected to include:

- `all_bios2`: participant bios, WVS value groups, communication styles, and optional past discussion memory.
- `pair_assignment_df`: pair rows with speaker IDs, pair IDs, topic metadata, familiarity, and number of turns.

The default input files used by the current script are:

```text
data/pair_discussion_data_dict-subset.pkl
data/sampled_for_nopersona_sim.csv
```

## Setup

Create and activate a Python environment, then install the common dependencies:

```bash
python -m pip install pandas numpy tqdm tiktoken openai google-genai packaging
```

For local Gemma runs, also install GPU-capable model dependencies:

```bash
python -m pip install torch transformers accelerate
```

The local Gemma path is GPU-only in the current code and will fail if CUDA is unavailable.

## API Keys

Hosted model runs require API keys in the environment:

```bash
export OPENAI_API_KEY="your-openai-key"
export GEMINI_API_KEY="your-google-key"
```

The script accepts these environment variables:

- OpenAI: `OPENAI_API_KEY` or `OPENAI_API_KEY_FALLBACK`
- Google GenAI: `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `GOOGLE_GENAI_API_KEY`

## Running Simulations

Run commands from the `simulation/` directory so the default sampled-user path resolves correctly:

```bash
cd /home/farah.atif/Desktop/value-simulation/simulation
```

Run with full persona details:

```bash
python run_pair_discussion.py 0 100 --model gpt-4o --persona
python run_pair_discussion.py 0 100 --model gemini-2.5-flash --persona
python run_pair_discussion.py 0 100 --model gemma-4-e4b --persona
```

Run without persona details:

```bash
python run_pair_discussion.py 0 100 --model gpt-4o --no-persona
python run_pair_discussion.py 0 100 --model gemini-2.5-flash --no-persona
python run_pair_discussion.py 0 100 --model gemma-4-e4b --no-persona
```

Run every pair in the selected row range instead of filtering by sampled users:

```bash
python run_pair_discussion.py 0 100 --model gemini-2.5-flash --no-persona --all-pairs
```

Resume participant bios from a previous output pickle:

```bash
python run_pair_discussion.py 100 200 --model gpt-4o --last-run previous_output.pkl
```

Write to a custom output path:

```bash
python run_pair_discussion.py 0 100 --model gpt-4o --output ../outputs/run-0-100.pkl
```

## Simulation Arguments

- `start`: start row index, inclusive.
- `end`: end row index, exclusive.
- `--model`: one of `gpt-4o`, `gemini-2.5-flash`, or `gemma-4-e4b`.
- `--persona`: include full persona, bio, familiarity, and communication-style details.
- `--no-persona`: use only WVS values and discussion context.
- `--last-run`: previous output pickle used to load `all_bios2`.
- `--data-dict`: custom input pickle path.
- `--output`: custom output pickle path.
- `--sampled-users`: CSV filter with a `user_id` column.
- `--all-pairs`: ignore sampled-user filtering.
- `--temp-gen`: generation temperature. Default is `0.7`.
- `--n-prev`: number of past discussions included in prompts. Default is `9`.
- `--step-size`: save interim outputs every N processed conversations. Default is `50`.

## Outputs

If `--output` is not provided, simulation pickles are written beside `run_pair_discussion.py` with this pattern:

```text
pair_discussion_output_data_dict-{persona|no-persona}-{model}-{start}-{end}.pkl
```

The output pickle contains:

- `conversations`: generated pair discussion rows.
- `errors`: turn-level parsing or generation errors.
- `n_in_toks`: approximate input token count.
- `n_out_toks`: approximate output token count.
- `api_usage`: usage and cost summary when available.
- `all_bios2`: participant bios, including any loaded prior memory.

Interim outputs are written every `--step-size` processed conversations.

## Evaluation and Analysis

- `Evaluation/sampling_persona.py` samples users across collapsed WVS value combinations and writes `sampled_for_nopersona_sim.csv`.
- `Evaluation/*.ipynb` contains simulation evaluation notebooks.
- `dialog_analysis/*.ipynb` contains dialogue-act tagging, topic-level similarity, and Wizard-dialogue analyses.
- `new_analysis/*.ipynb` contains faithfulness, drift, and classification analyses.
- `whom.py` merges participant change statistics with demographics and writes CSV summaries by gender, age bucket, and value grouping.

## Notes

- Model outputs are expected to be JSON-like dictionaries and are normalized with fallback values when fields are missing.
- Conversation-level evaluation is currently disabled in `run_pair_discussion.py`; the `evaluation` field is saved as an empty string.
- The repository currently has generated data and notebook outputs mixed with source code. Be careful when committing large output files.
