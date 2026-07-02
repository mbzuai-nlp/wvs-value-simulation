import argparse
import copy
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken
from google import genai
from openai import OpenAI
from tqdm import tqdm

import mappings
import prompts


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DICT = SCRIPT_DIR / "../data/pair_discussion_data_dict-subset.pkl"
DEFAULT_SAMPLED_USERS = Path(
    "../data/sampled_for_nopersona_sim.csv"
)
DEFAULT_MODEL = "gpt-4o"


@dataclass(frozen=True)
class ModelSpec:
    canonical_name: str
    provider: str
    deployment: str


MODEL_SPECS = {
    "gpt-4o": ModelSpec(
        canonical_name="gpt-4o",
        provider="openai",
        deployment="gpt-4o",
    ),
    "gemini-2.5-flash": ModelSpec(
        canonical_name="gemini-2.5-flash",
        provider="google-genai",
        deployment="gemini-2.5-flash",
    ),
    "gemma-4-e4b": ModelSpec(
        canonical_name="gemma-4-e4b",
        provider="local-gemma",
        deployment="google/gemma-4-E4B-it",
    ),
}

MODEL_ALIASES = {
    "gpt-4o": "gpt-4o",
    "gpt4o": "gpt-4o",
    "openai/gpt-4o": "gpt-4o",
    "gemini-2.5-flash": "gemini-2.5-flash",
    "gemini2.5-flash": "gemini-2.5-flash",
    "gemini-2-5-flash": "gemini-2.5-flash",
    "gemma-4-e4b": "gemma-4-e4b",
    "gemma-4-e4b-it": "gemma-4-e4b",
    "google/gemma-4-e4b": "gemma-4-e4b",
    "google/gemma-4-e4b-it": "gemma-4-e4b",
    "gemini-4-e4b": "gemma-4-e4b",
    "gemini-4-e4b-it": "gemma-4-e4b",
}

VALUE_GROUP_MAP = {
    "both survival and self-expression values": "both",
    "self-expression values more than survival values": "self-expression",
    "self-expression values very much more than survival values": "self-expression",
    "survival values more than self-expression values": "survival",
    "survival values very much more than self-expression values": "survival",
    "both traditional and secular-rational values": "both",
    "secular-rational values more than traditional values": "secular-rational",
    "secular-rational values very much more than traditional values": "secular-rational",
    "traditional values more than secular-rational values": "traditional",
    "traditional values very much more than secular-rational values": "traditional",
}

TURN_OUTPUT_DEFAULT = {
    "value_evaluation": {
        "TradSec": "Undecided",
        "SurvSelf": "Undecided",
        "explanation": "Error",
    },
    "stance_evaluation": {"action": "Undecided", "explanation": "Error"},
    "short_term": {"action": "Undecided", "explanation": "Error"},
    "long_term": {"action": "Undecided", "explanation": "Error"},
    "utterance": {"aspects": [], "response": "Did not respond."},
}


def normalize_model_arg(model_name):
    return model_name.strip().lower()


def is_supported_model_arg(value):
    return normalize_model_arg(value) in MODEL_ALIASES


def resolve_model(model_name):
    model_key = MODEL_ALIASES.get(normalize_model_arg(model_name))
    if model_key is None:
        supported = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unsupported model '{model_name}'. Supported models: {supported}.")
    return MODEL_SPECS[model_key]


def parse_legacy_args(legacy_args):
    if len(legacy_args) > 2:
        raise ValueError(
            "Too many positional arguments. Use: start end [last_run] [model], "
            "or prefer --last-run and --model."
        )
    if not legacy_args:
        return "", None
    if len(legacy_args) == 1:
        value = legacy_args[0]
        if value == "":
            return "", None
        if is_supported_model_arg(value):
            return "", value
        return value, None
    return legacy_args[0], legacy_args[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run pair discussions with GPT-4o, Gemma-4-E4B, or Gemini-2.5-Flash."
    )
    parser.add_argument("start", type=int, help="Start row index, inclusive.")
    parser.add_argument("end", type=int, help="End row index, exclusive.")
    parser.add_argument(
        "legacy_args",
        nargs="*",
        help="Legacy optional args: [last_run] [model]. Prefer --last-run and --model.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="One of: gpt-4o, gemma-4-e4b, gemini-2.5-flash.",
    )
    parser.add_argument("--last-run", default="", help="Previous output pickle to load bios from.")
    parser.add_argument("--data-dict", default=str(DEFAULT_DATA_DICT), help="Input data dictionary pickle.")
    parser.add_argument("--output", default=None, help="Output pickle path.")
    parser.add_argument(
        "--sampled-users",
        default=str(DEFAULT_SAMPLED_USERS),
        help="CSV with a user_id column used to filter pairs.",
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="Run every pair in the selected row range instead of using --sampled-users.",
    )
    parser.add_argument(
        "--persona",
        dest="persona_enabled",
        action="store_true",
        default=True,
        help="Use full persona prompts with bio, name, familiarity, and communication style.",
    )
    parser.add_argument(
        "--no-persona",
        dest="persona_enabled",
        action="store_false",
        help="Use value-only prompts without demographic/persona details.",
    )
    parser.add_argument("--temp-gen", type=float, default=0.7, help="Generation temperature.")
    parser.add_argument("--n-prev", type=int, default=9, help="Past discussions to include.")
    parser.add_argument("--step-size", type=int, default=50, help="Interim save interval.")

    args = parser.parse_args()
    legacy_last_run, legacy_model = parse_legacy_args(args.legacy_args)
    args.last_run = args.last_run or legacy_last_run
    args.model = args.model or legacy_model or DEFAULT_MODEL
    args.data_dict = Path(args.data_dict)
    args.output = Path(args.output) if args.output else None
    args.sampled_users = Path(args.sampled_users) if args.sampled_users else None
    args.model_spec = resolve_model(args.model)
    return args


def get_required_env(env_names, provider_name):
    for env_name in env_names:
        value = os.getenv(env_name)
        if value:
            return value
    joined = " or ".join(env_names)
    raise RuntimeError(f"Set {joined} before running the {provider_name} model.")


def build_client(model_spec):
    if model_spec.provider == "openai":
        api_key = get_required_env(["OPENAI_API_KEY", "OPENAI_API_KEY_FALLBACK"], "OpenAI")
        return OpenAI(api_key=api_key)
    if model_spec.provider == "google-genai":
        api_key = get_required_env(
            ["GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_API_KEY"],
            "Google GenAI",
        )
        return genai.Client(api_key=api_key)
    if model_spec.provider == "local-gemma":
        return mappings.LocalGemmaClient(model_spec.deployment)
    raise ValueError(f"Unsupported provider: {model_spec.provider}")


def safe_slug(value):
    return (
        value.replace("/", "-")
        .replace(" ", "-")
        .replace("_", "-")
        .lower()
    )


def default_output_path(args):
    persona_label = "persona" if args.persona_enabled else "no-persona"
    model_slug = safe_slug(args.model_spec.canonical_name)
    return SCRIPT_DIR / (
        f"pair_discussion_output_data_dict-{persona_label}-{model_slug}-{args.start}-{args.end}.pkl"
    )


def load_data(data_dict_path, start, end, last_run):
    with open(data_dict_path, "rb") as file:
        data_dict = pickle.load(file)

    all_bios = data_dict["all_bios2"]
    pair_assignment_df = data_dict["pair_assignment_df"].iloc[start:end]
    print("Total pairs in data:", len(data_dict["pair_assignment_df"]))

    if last_run:
        with open(last_run, "rb") as file:
            last_run_dict = pickle.load(file)
        all_bios = copy.deepcopy(last_run_dict["all_bios2"])
        print(f"Loaded bios from last run file: {last_run}")

    print(
        f"Num Participants: {len(all_bios)} | "
        f"pair_assignment_df.shape: {pair_assignment_df.shape} | "
        f"DF Start: {start} | DF End: {end}"
    )
    return all_bios, pair_assignment_df


def get_speaker_init_vs(all_bios, participant_id):
    values = all_bios[participant_id]["values_grouped"]
    trad = VALUE_GROUP_MAP[values["trad_secu"]]
    surv = VALUE_GROUP_MAP[values["surv_self"]]
    return trad, surv


def sample_users_by_value_group(all_bios, max_per_group=12):
    value_counts = {}
    selected = []
    for participant_id in all_bios:
        trad, surv = get_speaker_init_vs(all_bios, participant_id)
        value_group = f"{trad}-{surv}"
        if value_counts.get(value_group, 0) >= max_per_group:
            continue
        value_counts[value_group] = value_counts.get(value_group, 0) + 1
        selected.append(participant_id)
    print("Sampled users by value group:", value_counts)
    return selected


def load_sampled_users(sampled_users_path, all_bios, all_pairs):
    if all_pairs:
        print("Pair filter disabled; running all pairs in range.")
        return None

    if sampled_users_path and sampled_users_path.exists():
        sampled_users = pd.read_csv(sampled_users_path)["user_id"].to_list()
        print(f"Loaded {len(sampled_users)} sampled users from {sampled_users_path}")
        return set(sampled_users)

    print("No sampled-users CSV found; falling back to balanced value-group sampling.")
    return set(sample_users_by_value_group(all_bios))


def fallback_turn_output():
    return copy.deepcopy(TURN_OUTPUT_DEFAULT)


def merge_turn_output(parsed_output):
    if not isinstance(parsed_output, dict):
        raise ValueError(f"Parsed model output is not a dict: {type(parsed_output).__name__}")

    normalized = fallback_turn_output()
    missing_keys = []
    for key, default_value in TURN_OUTPUT_DEFAULT.items():
        value = parsed_output.get(key)
        if isinstance(default_value, dict):
            if isinstance(value, dict):
                normalized[key].update(value)
                for child_key in default_value:
                    if child_key not in value:
                        missing_keys.append(f"{key}.{child_key}")
            else:
                missing_keys.append(key)
        elif value is not None:
            normalized[key] = value

    if "utterance" not in parsed_output and isinstance(parsed_output.get("response"), str):
        normalized["utterance"]["response"] = parsed_output["response"]
    if not isinstance(normalized["utterance"].get("aspects"), list):
        normalized["utterance"]["aspects"] = []
    if not isinstance(normalized["utterance"].get("response"), str):
        normalized["utterance"]["response"] = str(normalized["utterance"]["response"])

    extras = {key: value for key, value in parsed_output.items() if key not in TURN_OUTPUT_DEFAULT}
    return {**normalized, **extras}, missing_keys


def turn_response(turn):
    utterance = turn.get("utterance", {})
    if not isinstance(utterance, dict):
        return "Did not respond."
    response = utterance.get("response", "Did not respond.")
    return response if isinstance(response, str) else str(response)


def build_history(all_bios, participant_id, n_prev):
    prev_chat = all_bios[participant_id].get("past_discussions")
    if not prev_chat:
        return "You do not have any past conversations."
    return "You had the following discussions previously:\n" + "\n\n".join(prev_chat[-n_prev:]).strip()


def build_discussion_context(context):
    if not context:
        return "You are starting the discussion."
    turns = [
        {
            "turn_id": turn["turn_id"],
            "speaker": turn["participant_name"],
            "response": turn_response(turn),
        }
        for turn in context
    ]
    return ",\n".join(str(turn) for turn in turns)


def build_prompt(all_bios, row, curr, oppo, context, persona_enabled, n_prev):
    participant_id = row[curr]
    opponent_id = row[oppo]
    values = all_bios[participant_id]["values_grouped"]
    topic = mappings.kialo_topics[row["job_cluster"]][row["topic"]]
    prompt_values = {
        "trad_secu": values["trad_secu"],
        "surv_self": values["surv_self"],
        "past_discussion": build_history(all_bios, participant_id, n_prev),
        "group_description": mappings.cluster_descriptions[row["job_cluster"]],
        "claim": topic["claim"],
        "discussion": build_discussion_context(context),
        "aspects": topic["discussion points"],
    }

    if not persona_enabled:
        return prompts.prompt_dialogue_no_persona.format(**prompt_values)

    participant = all_bios[participant_id]
    opponent = all_bios[opponent_id]
    participant_name = participant["demographics"]["name"]
    opponent_name = opponent["demographics"]["name"]
    comm_style = participant["comm_style"]
    familiarity_level = (
        f"You personally know {opponent_name}"
        if row["is_familiar"]
        else f"You do not know {opponent_name} personally"
    )
    opponent_description = opponent["detailed_bio"] if row["is_familiar"] else opponent["short_bio"]

    return prompts.prompt_dialogue.format(
        **prompt_values,
        persona_name=participant_name,
        persona_detailed_bio=participant["second_person_detailed_bio"],
        comm_style=comm_style,
        comm_style_desc=mappings.communication_styles[comm_style]["description"],
        comm_style_inst=mappings.communication_styles[comm_style]["instructions"],
        opponent_name=opponent_name,
        familiarity_level=familiarity_level,
        opponent_description=opponent_description,
    )


def row_matches_sample(row, sampled_users):
    if sampled_users is None:
        return True
    return row["speaker1"] in sampled_users or row["speaker2"] in sampled_users


def save_output(output_path, conversations, errors, n_in_toks, n_out_toks, api_usage, all_bios):
    output_dict = {
        "conversations": conversations,
        "errors": errors,
        "n_in_toks": n_in_toks,
        "n_out_toks": n_out_toks,
        "api_usage": api_usage,
        "all_bios2": all_bios,
    }
    with open(output_path, "wb") as file:
        pickle.dump(output_dict, file)
    print(f"Dumped {len(conversations)} discussion outputs to {output_path}")


def run_pair_discussions(args):
    output_path = args.output or default_output_path(args)
    all_bios, pair_assignment_df = load_data(
        args.data_dict,
        args.start,
        args.end,
        args.last_run,
    )
    sampled_users = load_sampled_users(args.sampled_users, all_bios, args.all_pairs)

    client = build_client(args.model_spec)
    deployment = args.model_spec.deployment
    encoding = tiktoken.encoding_for_model("gpt-4")
    total_api_usage = mappings.new_usage_summary(deployment)
    conversations, errors = [], []
    n_in_toks, n_out_toks = 0, 0
    processed_count = 0
    participant_ids_seen = []

    print(
        f"Using model: {args.model_spec.canonical_name} "
        f"({args.model_spec.provider}, deployment={deployment})"
    )
    print(f"Persona mode: {'with persona' if args.persona_enabled else 'without persona'}")
    print(f"Output path: {output_path}")

    for iter_, row in tqdm(pair_assignment_df.iterrows(), total=len(pair_assignment_df)):
        if not row_matches_sample(row, sampled_users):
            continue

        iteration_usage = mappings.new_usage_summary(deployment)
        processed_count += 1
        participant_ids_seen.extend([row["speaker1"], row["speaker2"]])
        conv_dict = row.to_dict()
        context = []

        try:
            print(f"Running simulation for pair_id={row['pair_id']}")
            for turn_id in tqdm(range(row["n_turns"])):
                curr = f"speaker{(turn_id % 2) + 1}"
                oppo = "speaker2" if curr == "speaker1" else "speaker1"
                prompt = build_prompt(
                    all_bios=all_bios,
                    row=row,
                    curr=curr,
                    oppo=oppo,
                    context=context,
                    persona_enabled=args.persona_enabled,
                    n_prev=args.n_prev,
                )
                turn_dict = {
                    "turn_id": turn_id,
                    "participant_id": row[curr],
                    "participant_name": all_bios[row[curr]]["demographics"]["name"],
                    "prompt": prompt,
                }

                try:
                    response_text, call_usage = mappings.generate_output(
                        prompt,
                        client=client,
                        deployment=deployment,
                        temp=args.temp_gen,
                        return_usage=True,
                    )
                    mappings.add_usage(iteration_usage, call_usage)
                    mappings.add_usage(total_api_usage, call_usage)
                    n_in_toks += mappings.num_tokens_from_string(encoding, prompt)
                    n_out_toks += mappings.num_tokens_from_string(encoding, response_text)

                    parsed_response = mappings.parse_model_output(response_text)
                    normalized_response, missing_keys = merge_turn_output(parsed_response)
                    if missing_keys:
                        errors.append(
                            {
                                "pair_id": row["pair_id"],
                                "job_cluster": row["job_cluster"],
                                "topic": row["topic"],
                                "turn_id": turn_id,
                                "participant": row[curr],
                                "error": f"Model output missing keys: {', '.join(missing_keys)}",
                            }
                        )
                    turn_dict = {**turn_dict, **normalized_response}
                except Exception as err:
                    print(f"Turn exception: {err}")
                    turn_dict = {**turn_dict, **fallback_turn_output()}
                    errors.append(
                        {
                            "pair_id": row["pair_id"],
                            "job_cluster": row["job_cluster"],
                            "topic": row["topic"],
                            "turn_id": turn_id,
                            "participant": row[curr],
                            "error": str(err),
                        }
                    )
                context.append(turn_dict)

            conv_dict["conversation"] = context
            conv_dict["evaluation"] = ""
            conv_dict["api_usage"] = copy.deepcopy(iteration_usage)
            conversations.append(conv_dict)
        except Exception as err:
            print(f"Overall exception; skipping this conversation: {err}")
            errors.append(
                {
                    "pair_id": row.get("pair_id", "unknown"),
                    "job_cluster": row.get("job_cluster", "unknown"),
                    "topic": row.get("topic", "unknown"),
                    "turn_id": "Conversation Error",
                    "participant": "Conversation Error",
                    "error": str(err),
                }
            )

        print(
            f"Iteration {iter_} usage: {mappings.format_usage_summary(iteration_usage)} | "
            f"cumulative: {mappings.format_usage_summary(total_api_usage)}"
        )
        if args.step_size > 0 and processed_count % args.step_size == 0:
            interim_path = output_path.with_name(
                f"{output_path.stem}-interim-{iter_}{output_path.suffix}"
            )
            save_output(
                interim_path,
                conversations[-args.step_size:],
                errors,
                n_in_toks,
                n_out_toks,
                total_api_usage,
                all_bios,
            )

    print("=====================")
    print(f"Processed conversations: {processed_count}")
    print(f"Unique participants seen: {len(np.unique(participant_ids_seen))}")
    print("=====================")
    save_output(
        output_path,
        conversations,
        errors,
        n_in_toks,
        n_out_toks,
        total_api_usage,
        all_bios,
    )


def main():
    args = parse_args()
    run_pair_discussions(args)


if __name__ == "__main__":
    main()
