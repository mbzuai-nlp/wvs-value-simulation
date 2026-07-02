from google.genai import types
from types import SimpleNamespace
import ast
import json
from packaging.version import Version

GEMMA4_MIN_TRANSFORMERS_VERSION = Version("5.5.0")


def _is_gemma4_model(model_id):
    return "gemma-4-" in model_id.lower()


def _load_local_gemma_dependencies():
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "LocalGemmaClient requires torch and transformers. "
            "Use the Google GenAI/Gemini API path for remote Gemma models."
        ) from exc

    return torch, transformers, AutoModelForCausalLM, AutoProcessor, AutoTokenizer


def _ensure_local_model_is_supported(model_id, transformers_module):
    if _is_gemma4_model(model_id) and Version(transformers_module.__version__) < GEMMA4_MIN_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"{model_id} requires transformers >= {GEMMA4_MIN_TRANSFORMERS_VERSION}. "
            f"This environment has transformers {transformers_module.__version__}, which crashes while reading "
            "Gemma 4 tokenizer_config.json. Upgrade with: "
            f'python -m pip install -U "transformers>={GEMMA4_MIN_TRANSFORMERS_VERSION}" accelerate'
        )


class LocalGemmaClient:
    def __init__(self, model_id):
        self.model_id = model_id
        (
            self.torch,
            transformers_module,
            AutoModelForCausalLM,
            AutoProcessor,
            AutoTokenizer,
        ) = _load_local_gemma_dependencies()
        _ensure_local_model_is_supported(model_id, transformers_module)
        if not self.torch.cuda.is_available():
            raise RuntimeError(
                f"Local model {model_id} is configured to run on GPU only, but CUDA is unavailable. "
                f"PyTorch was built with CUDA {self.torch.version.cuda}. "
                "Fix the NVIDIA driver / PyTorch CUDA mismatch before running this script; "
                "otherwise the model would fall back to CPU and run extremely slowly."
            )

        gpu_names = [self.torch.cuda.get_device_name(i) for i in range(self.torch.cuda.device_count())]
        print(f"Loading local model {model_id} on GPU(s): {gpu_names}")
        try:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.tokenizer = getattr(self.processor, "tokenizer", None)
        except Exception:
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        dtype = self.torch.bfloat16
        model_kwargs = {"torch_dtype": dtype, "device_map": {"": 0}}

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        self._ensure_model_is_on_gpu()
        print(f"Loaded local model {model_id} with dtype={dtype} on cuda:0")

    def _ensure_model_is_on_gpu(self):
        hf_device_map = getattr(self.model, "hf_device_map", None)
        if hf_device_map:
            non_gpu = {module: device for module, device in hf_device_map.items() if str(device) in {"cpu", "disk"}}
            if non_gpu:
                raise RuntimeError(
                    f"Model was partly offloaded outside GPU: {non_gpu}. "
                    "Reduce model size or free GPU memory; CPU/disk offload is disabled for this run."
                )
            return

        first_param = next(self.model.parameters(), None)
        if first_param is None or first_param.device.type != "cuda":
            device = None if first_param is None else first_param.device
            raise RuntimeError(f"Model loaded on {device}, not CUDA.")

    def chat_completion(self, model, messages, temperature=0.0, max_tokens=4096, response_format=None):
        template_owner = self.processor if self.processor is not None else self.tokenizer
        try:
            prompt = template_owner.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = template_owner.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        if self.processor is not None:
            inputs = self.processor(text=prompt, return_tensors="pt")
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt")

        input_device = self.torch.device("cuda:0" if self.torch.cuda.is_available() else "cpu")
        inputs = {k: v.to(input_device) for k, v in inputs.items()}

        generation_kwargs = {
            "max_new_tokens": max_tokens,
        }
        if self.tokenizer is not None and self.tokenizer.eos_token_id is not None:
            generation_kwargs["pad_token_id"] = self.tokenizer.eos_token_id
        if temperature and temperature > 0:
            generation_kwargs["do_sample"] = True
            generation_kwargs["temperature"] = temperature
        else:
            generation_kwargs["do_sample"] = False

        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **generation_kwargs)

        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        if self.processor is not None:
            raw_text = self.processor.decode(new_tokens, skip_special_tokens=False).strip()
            if hasattr(self.processor, "parse_response"):
                parsed = self.processor.parse_response(raw_text)
                if isinstance(parsed, dict) and isinstance(parsed.get("content"), str):
                    generated_text = parsed["content"].strip()
                else:
                    generated_text = parsed.strip() if isinstance(parsed, str) else str(parsed).strip()
            else:
                generated_text = self.processor.decode(new_tokens, skip_special_tokens=True).strip()
        else:
            generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=generated_text))]
        )


def _extract_braced_block(text):
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    return text[start:]


def _has_expected_output_keys(parsed):
    expected_keys = {
        "value_evaluation",
        "stance_evaluation",
        "short_term",
        "long_term",
        "utterance",
        "summary",
        "participants",
    }
    return any(key in parsed for key in expected_keys)


def parse_model_output(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()

    cleaned = _extract_braced_block(cleaned).strip()

    for candidate in (cleaned, cleaned.replace("\t", " ")):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and isinstance(parsed.get("content"), str) and not _has_expected_output_keys(parsed):
                return parse_model_output(parsed["content"])
            return parsed
        except Exception:
            pass
        try:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, dict) and isinstance(parsed.get("content"), str) and not _has_expected_output_keys(parsed):
                return parse_model_output(parsed["content"])
            return parsed
        except Exception:
            pass

    raise ValueError(f"Could not parse model output as dict. Raw output starts with: {text[:300]!r}")

def num_tokens_from_string(encoding, s, default=3):
    """Returns the number of tokens in a text string."""
    return len(encoding.encode(s)) + default

def calculate_cost(n_toks, mdl="gpt4o"):
    model_rates = {"gpt4o": {"in_rate": 2.5, "out_rate": 10.0}, 
                   "gpt4o-mini": {"in_rate": 0.15, "out_rate": 0.6}}
    denom = 1000000
    in_, out_ = (model_rates[mdl]["in_rate"]*n_toks)/denom, (model_rates[mdl]["out_rate"]*n_toks)/denom
    print(f"{mdl} || Input cost: ${round(in_, 4)} | Output cost: ${round(out_, 4)} | Tot. cost: ${round(in_+out_, 4)}")

GOOGLE_GENAI_PRICING_PER_1M = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-3-pro-preview": {"input": 2.00, "output": 12.00},
    "gemma-3-27b-it": {"input": 0.0, "output": 0.0},
    "gemma-4-e4b-it": {"input": 0.0, "output": 0.0},
    "gemma-4-26b-a4b-it": {"input": 0.0, "output": 0.0},
    "gemma-4-31b-it": {"input": 0.0, "output": 0.0},
}


def normalize_google_model_name(model_name):
    normalized = model_name.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized.split("/", 1)[1]
    if normalized.startswith("google/"):
        normalized = normalized.split("/", 1)[1]
    return normalized


def new_usage_summary(model_name):
    normalized_model = normalize_google_model_name(model_name)
    return {
        "model": normalized_model,
        "input_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0 if normalized_model in GOOGLE_GENAI_PRICING_PER_1M else None,
        "pricing_known": normalized_model in GOOGLE_GENAI_PRICING_PER_1M,
    }


def _safe_token_count(value, default=0):
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


def google_genai_usage_from_response(response, model_name):
    usage = new_usage_summary(model_name)
    metadata = getattr(response, "usage_metadata", None)
    if metadata is None:
        usage["cost_usd"] = None
        return usage

    input_tokens = _safe_token_count(getattr(metadata, "prompt_token_count", None))
    output_tokens = _safe_token_count(getattr(metadata, "candidates_token_count", None))
    thought_tokens = _safe_token_count(getattr(metadata, "thoughts_token_count", None))
    total_tokens = _safe_token_count(
        getattr(metadata, "total_token_count", None),
        input_tokens + output_tokens + thought_tokens,
    )

    usage.update({
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thought_tokens": thought_tokens,
        "total_tokens": total_tokens,
    })

    rates = GOOGLE_GENAI_PRICING_PER_1M.get(usage["model"])
    if rates is None:
        usage["cost_usd"] = None
    else:
        billable_output_tokens = output_tokens + thought_tokens
        usage["cost_usd"] = (
            (input_tokens / 1_000_000) * rates["input"]
            + (billable_output_tokens / 1_000_000) * rates["output"]
        )

    return usage


def chat_completion_usage_from_response(response, model_name):
    usage = new_usage_summary(model_name)
    metadata = getattr(response, "usage", None)
    if metadata is None:
        usage["cost_usd"] = None
        return usage

    input_tokens = _safe_token_count(
        getattr(metadata, "prompt_tokens", None),
        _safe_token_count(getattr(metadata, "input_tokens", None)),
    )
    output_tokens = _safe_token_count(
        getattr(metadata, "completion_tokens", None),
        _safe_token_count(getattr(metadata, "output_tokens", None)),
    )
    total_tokens = _safe_token_count(
        getattr(metadata, "total_tokens", None),
        input_tokens + output_tokens,
    )

    usage.update({
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thought_tokens": 0,
        "total_tokens": total_tokens,
    })

    rates = GOOGLE_GENAI_PRICING_PER_1M.get(usage["model"])
    if rates is None:
        usage["cost_usd"] = None
    else:
        usage["cost_usd"] = (
            (input_tokens / 1_000_000) * rates["input"]
            + (output_tokens / 1_000_000) * rates["output"]
        )

    return usage


def add_usage(target, increment):
    if not increment:
        return target

    for key in ("input_tokens", "output_tokens", "thought_tokens", "total_tokens"):
        target[key] = target.get(key, 0) + increment.get(key, 0)

    if target.get("cost_usd") is None or increment.get("cost_usd") is None:
        target["cost_usd"] = None
    else:
        target["cost_usd"] += increment.get("cost_usd", 0.0)

    target["pricing_known"] = target.get("pricing_known", True) and increment.get("pricing_known", True)
    return target


def format_usage_summary(usage):
    cost = usage.get("cost_usd")
    cost_text = "unknown" if cost is None else f"${cost:.6f}"
    return (
        f"cost={cost_text} | "
        f"in={usage.get('input_tokens', 0)} | "
        f"out={usage.get('output_tokens', 0)} | "
        f"thought={usage.get('thought_tokens', 0)} | "
        f"total={usage.get('total_tokens', 0)}"
    )


def generate_output(prompt, client, deployment, temp=0.0, max_tokens=4096, return_usage=False):
    usage = None
    if deployment.startswith("gemini"):
        response = client.models.generate_content(
            model=deployment,
            config={
                'system_instruction': "You are a great assistant",
                'temperature': temp,
                'response_mime_type': 'application/json'
                # 'response_schema': DialogueAnalysisList,
                },
                contents= prompt
            ) 
        generated_text = response.text
        usage = google_genai_usage_from_response(response, deployment)
    elif "gemma" in deployment.lower():
        # Support both local Gemma client (LocalGemmaClient.chat_completion)
        # and remote Google GenAI client (genai.Client.chat.completions.create).
        if hasattr(client, "chat_completion"):
            response = client.chat_completion(
                model=deployment,
                messages=[
                    {"role": "system", "content": "You are a great assistant. Always return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=temp,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            generated_text = response.choices[0].message.content.strip()
        elif hasattr(client, "models") and hasattr(getattr(client, "models"), "generate_content"):
            # Remote Google GenAI client - use models.generate_content (similar to gemini handling)
            response = client.models.generate_content(
                model=deployment,
                config={
                    'system_instruction': "You are a great assistant",
                    'temperature': temp,
                    'response_mime_type': 'application/json'
                },
                contents=prompt,
            )
            generated_text = response.text
            usage = google_genai_usage_from_response(response, deployment)
        elif hasattr(client, "chat") and hasattr(getattr(client, "chat"), "completions"):
            # Google genai.Client uses client.chat.completions.create(...)
            response = client.chat.completions.create(
                model=deployment,
                messages=[
                    {"role": "system", "content": "You are a great assistant. Always return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=temp,
                max_tokens=max_tokens,
            )
            # response shape similar to other chat APIs
            generated_text = response.choices[0].message.content.strip()
        else:
            # Fallback: try to call a generic chat completion interface
            response = client.chat.completions.create(
                model=deployment,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                max_tokens=max_tokens,
            )
            generated_text = response.choices[0].message.content.strip()
    else:    
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": "You are a great assistant. Always return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=temp,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

        generated_text = response.choices[0].message.content.strip()
        usage = chat_completion_usage_from_response(response, deployment)
    if return_usage:
        return generated_text, usage
    return generated_text
    
def revise_occupation(status, group):
    if group == "Unknown":
        if "housewife" in status.lower():
            return "Housewife"
        elif "unemployed" in status.lower():
            return "Unemployed"
        elif "student" in status.lower():
            return "Student"
        elif "retired" in status.lower():
            return "Retired"
        elif "self employed" in status.lower():
            return "Sales"
        elif "full time" or "part time" in status.lower():
            return "Professional and technical"
        else:
            return "Other"
    else:
        if group == "JP,KG,TJ: Other":
            return "Other"
        else:
            return group

def cluster_values(value_dict):
    trad, secu, surv, self_ = 0, 0, 0, 0
    trad_secu, surv_self = None, None
    if value_dict["god"] in [3, 4, 5]:
        trad += 1
    else:
        secu += 1
    
    if value_dict["autonomy_index"] in [1, 2]:
        trad += 1
    else:
        secu += 1
        
    if value_dict["abortion"] in [1, 2]:
        trad += 1
    else:
        secu += 1
        
    if value_dict["national"] in [1, 2]:
        trad += 1
    else:
        secu += 1
        
    if value_dict["authority"] in [1, 2]:
        trad += 1
    else:
        secu += 1
        
    if value_dict["post_materialist"] in [1]:
        surv += 1
    else:
        self_ += 1
        
    if value_dict["happiness"] in [3, 4]:
        surv += 1
    else:
        self_ += 1
        
    if value_dict["homosexuality"] in [1, 2]:
        surv += 1
    else:
        self_ += 1
        
    if value_dict["petition"] in [3]:
        surv += 1
    else:
        self_ += 1
        
    if value_dict["trust"] in [2]:
        surv += 1
    else:
        self_ += 1
    
    if trad-secu >= 4:
        trad_secu = "traditional values very much more than secular-rational values"
    elif trad-secu >= 2 and trad-secu <= 3:
        trad_secu = "traditional values more than secular-rational values"
    elif trad-secu >= -1 and trad-secu <= 1:
        trad_secu = "both traditional and secular-rational values"
    elif trad-secu >= -3 and trad-secu <= -2:
        trad_secu = "secular-rational values more than traditional values"
    else:
        trad_secu = "secular-rational values very much more than traditional values"

    if surv-self_ >= 4:
        surv_self = "survival values very much more than self-expression values"
    elif surv-self_ >= 2 and surv-self_ <= 3:
        surv_self = "survival values more than self-expression values"
    elif surv-self_ >= -1 and surv-self_ <= 1:
        surv_self = "both survival and self-expression values"
    elif surv-self_ >= -3 and surv-self_ <= -2:
        surv_self = "self-expression values more than survival values"
    else:
        surv_self = "self-expression values very much more than survival values"
    return {"trad_secu": trad_secu, "surv_self": surv_self, 
            "remove": True if trad_secu is None or surv_self is None else False}

communication_styles = {
    "High Persuasive and High Receptive": {
        "description": "actively convinces others with strong arguments while being open to feedback and opposing views.",
        "instructions": "speak assertively, provide logical arguments, and actively acknowledge and integrate others' points into your responses."
    },
    "High Persuasive and Low Receptive": {
        "description": "strongly argues their point without considering or integrating opposing views.",
        "instructions": "focus on presenting your arguments forcefully, dismiss opposing viewpoints, and avoid changing your stance."
    },
    "Low Persuasive and High Receptive": {
        "description": "listens and adapts to others' perspectives without forcefully asserting their own.",
        "instructions": "prioritize understanding and affirming others' points, ask clarifying questions, and avoid asserting or defending your own views strongly."
    },
    "Low Persuasive and Low Receptive": {
        "description": "avoids strong arguments and resists engaging with opposing viewpoints.",
        "instructions": "provide minimal input, avoid strong stances, and resist incorporating others' arguments or adapting your views."
    }
}

job_clusters = {
    'Service': "Service, Sales, and Clerical Roles", 'Sales': "Service, Sales, and Clerical Roles",
    'Clerical': "Service, Sales, and Clerical Roles", 'Unemployed': "Unemployed, Retired, and Housewife Roles", 
    'Retired': "Unemployed, Retired, and Housewife Roles", 'Housewife': "Unemployed, Retired, and Housewife Roles",
    'Professional and technical': "Professional, Technical, and Skilled Workers",
    'Skilled worker': "Professional, Technical, and Skilled Workers",
    'Higher administrative': "Professional, Technical, and Skilled Workers",
    'Farm worker': "Farm Workers, Farm Owners, Semi-Skilled, and Unskilled Workers",
    'Unskilled worker': "Farm Workers, Farm Owners, Semi-Skilled, and Unskilled Workers",
    'Farm owner, farm manager': "Farm Workers, Farm Owners, Semi-Skilled, and Unskilled Workers",
    'Semi-skilled worker': "Farm Workers, Farm Owners, Semi-Skilled, and Unskilled Workers", 
    'Student': "Students", "Other": "Service, Sales, and Clerical Roles"}

cluster_descriptions = {
    'Farm Workers, Farm Owners, Semi-Skilled, and Unskilled Workers': "people in manual labor and agriculture-related roles, such as farm workers, farm owners, semi-skilled, and unskilled workers",
    'Professional, Technical, and Skilled Workers': "people in specialized knowledge-based roles, such as professional, technical, and skilled workers",
    'Service, Sales, and Clerical Roles': "people in jobs requiring interaction with customers or clients, such as service, sales, and clerical roles",
    'Students': "students",
    'Unemployed, Retired, and Housewife Roles': "people in non-working or informal roles in society, such as unemployed, retired, and housewife roles"}

kialo_topics = {
    "Farm Workers, Farm Owners, Semi-Skilled, and Unskilled Workers": {
        "Water Usage Limits for Farmers": {
            "description": "In a drought-prone region, the government proposes strict limits on water usage for irrigation to conserve dwindling water resources. The policy includes penalties for exceeding allocated amounts. While aimed at sustainability, this has raised concerns among farmers about the potential impact on crop yields and livelihoods.",
            "claim": "Water usage limits for farmers are essential to ensure sustainable water management in drought-prone regions.",
            "discussion points": [
                "Effectiveness of water usage limits in combating water scarcity.",
                "Alternative conservation methods and their feasibility.",
                "Economic impacts on small-scale vs. large-scale farmers.",
                "Long-term environmental benefits of such policies.",
                "Potential challenges in monitoring and enforcement."
            ]
        },
        "Climate-Resilient Farming Practices": {
            "description": "To tackle unpredictable weather patterns, the government proposes incentivizing climate-resilient crops and sustainable farming practices. This policy requires significant investment and farmer cooperation.",
            "claim": "Incentivizing climate-resilient farming practices is crucial to secure agriculture against unpredictable weather patterns.",
            "discussion points": [
                "Economic feasibility for small and large farms.",
                "Effectiveness of government outreach programs in promoting adoption.",
                "Potential long-term benefits for food security.",
                "The role of research in developing climate-resilient crops.",
                "The financial burden on governments or farmers for the transition."
            ]
        },
        "Farmers' Access to Fair Pricing": {
            "description": "Farmers in the region report difficulties in getting fair prices for their produce due to middlemen and fluctuating market demands. A proposed government policy suggests introducing a minimum support price (MSP) for key crops.",
            "claim": "Introducing a minimum support price for crops ensures fair pricing and economic security for farmers.",
            "discussion points": [
                "Effectiveness of MSP in stabilizing farmer incomes.",
                "Potential impacts on consumer prices and inflation.",
                "Challenges in implementing MSP for diverse crops.",
                "The role of cooperatives in bypassing middlemen.",
                "Government's ability to sustain MSP programs long-term."
            ]
        }
    },
    "Professional, Technical, and Skilled Workers": {
        "Local Ethical Standards for Global Tech": {
            "description": "A tech company faces backlash after launching a product considered unethical by local standards in one region. Employees must discuss whether to adapt the product to local norms, defend the current product, or withdraw it altogether.",
            "claim": "Adapting global products to local ethical standards is necessary to maintain trust and inclusivity.",
            "discussion points": [
                "How adapting products affects global consistency and brand identity.",
                "Financial and operational implications of adaptation or withdrawal.",
                "The ethical responsibility of respecting local norms.",
                "The influence of such decisions on customer loyalty.",
                "Role of employee feedback in resolving the crisis."
            ]
        },
        "Remote Work Policy Changes": {
            "description": "In light of declining productivity, a company is reconsidering its remote work policy and proposing a hybrid model. Discuss the implications of such a shift for both employees and the company.",
            "claim": "Shifting to a hybrid work model balances employee flexibility with organizational productivity.",
            "discussion points": [
                "Productivity impacts of hybrid work models.",
                "Effects on employee morale and work-life balance.",
                "Equity concerns between remote and in-office employees.",
                "Cost implications for employees and employers.",
                "Challenges in maintaining collaboration and innovation."
            ]
        },
        "AI-Driven Recruitment Systems": {
            "description": "A company plans to implement AI-driven recruitment systems to reduce biases and improve efficiency. However, concerns arise regarding fairness, transparency, and potential biases in the AI algorithms.",
            "claim": "AI-driven recruitment systems can improve efficiency and reduce biases in hiring processes.",
            "discussion points": [
                "Potential for AI to minimize human biases.",
                "Risks of perpetuating algorithmic biases.",
                "Transparency and accountability in decision-making.",
                "Impact on diversity and inclusion initiatives.",
                "Cost-effectiveness compared to traditional methods."
            ]
        }
    },
    "Service, Sales, and Clerical Roles": {
        "Attendance Policies During Peak Seasons": {
            "description": "A multinational retail chain experiences delays due to inconsistent staff attendance during the global holiday season. Management proposes stricter attendance policies to resolve the issue.",
            "claim": "Stricter attendance policies during peak seasons ensure smoother operations and customer satisfaction.",
            "discussion points": [
                "Effectiveness of stricter policies in improving attendance.",
                "Impact on employee morale and retention.",
                "Balancing operational needs with employee flexibility.",
                "Incentives as alternatives to stricter policies.",
                "Potential risks of higher turnover rates."
            ]
        },
        "Impact of Automation in Retail": {
            "description": "Retail chains are introducing automation for inventory management and cashier tasks to improve efficiency. Employees are concerned about potential job losses and changes in roles.",
            "claim": "Automation in retail enhances operational efficiency but requires careful management of employee transitions.",
            "discussion points": [
                "Extent of operational efficiency improvements.",
                "Impact on employment rates and job security.",
                "Effects of automation on customer service quality.",
                "Retraining opportunities for affected employees.",
                "Long-term economic impacts on the retail sector."
            ]
        },
        "Employee Unionization in Retail": {
            "description": "Retail employees propose forming unions to advocate for better wages and working conditions. Employers are concerned about potential disruptions and increased costs.",
            "claim": "Unionization empowers employees but requires careful handling to avoid operational disruptions.",
            "discussion points": [
                "Effectiveness of unions in improving employee conditions.",
                "Potential for strikes and operational disruptions.",
                "Economic implications for retail companies.",
                "Balancing employee rights with company needs.",
                "Historical successes and challenges of unions in retail."
            ]
        }
    },
    "Students": {
        "AI-Driven Education and Assessment": {
            "description": "A university announces a major shift to online learning and AI-driven assessments to make education more inclusive. Students are concerned about the effects on fairness, creativity, and traditional learning experiences.",
            "claim": "AI-driven assessments can enhance inclusivity and accessibility in education but may compromise fairness and creativity.",
            "discussion points": [
                "Potential for AI to enhance inclusivity in education.",
                "Risks of losing traditional methods' human touch.",
                "Challenges in designing fair and bias-free AI systems.",
                "Opportunities for improving creativity through new AI tools.",
                "Accessibility issues for students with limited resources."
            ]
        },
        "Cost of Higher Education": {
            "description": "The rising cost of higher education has led to debates about the role of tuition fees, government subsidies, and student loans in providing equitable access to education.",
            "claim": "Affordable education is essential for creating equitable opportunities for all students.",
            "discussion points": [
                "Impact of tuition fees on access to education.",
                "Effectiveness of government subsidies in reducing costs.",
                "Long-term consequences of student debt on graduates.",
                "Alternative funding models like income-based repayment.",
                "Role of private institutions in driving up costs."
            ]
        },
        "Mental Health Support in Universities": {
            "description": "Reports of increased stress and anxiety among students lead universities to propose mandatory mental health workshops and improved counseling services. While many support this, others argue it might not address underlying systemic pressures.",
            "claim": "Mandatory mental health initiatives address student well-being but require systemic reforms for lasting impact.",
            "discussion points": [
                "Effectiveness of mandatory workshops in improving mental health.",
                "Potential stigma around accessing mental health services.",
                "Role of academic pressures in student mental health issues.",
                "Impact on academic performance and campus culture.",
                "Alternatives to mandatory initiatives, such as voluntary peer support groups."
            ]
        }
    },
    "Unemployed, Retired, and Housewife Roles": {
        "Unemployment Benefits Program": {
            "description": "The government announces a new unemployment benefits program, but eligibility criteria and funding mechanisms are debated within communities.",
            "claim": "Unemployment benefits programs provide essential support but require fair eligibility criteria and sustainable funding mechanisms.",
            "discussion points": [
                "Fairness in determining eligibility criteria.",
                "Impact on government budgets and taxpayers.",
                "Potential for benefits to discourage job-seeking.",
                "Role of local communities in distributing benefits.",
                "Long-term economic implications of such programs."
            ]
        },
        "Financial Independence for Homemakers": {
            "description": "Advocacy groups propose financial support schemes for homemakers to recognize their unpaid labor and promote financial independence. Critics question the economic feasibility and its impact on traditional family dynamics.",
            "claim": "Providing financial support for homemakers recognizes unpaid labor and promotes equality.",
            "discussion points": [
                "Economic feasibility of large-scale financial support schemes.",
                "Impact on traditional family dynamics and gender roles.",
                "Ways to measure and value homemaking contributions.",
                "Potential influence on household financial planning.",
                "Long-term societal benefits of such recognition."
            ]
        },
        "Retirement Age Adjustments": {
            "description": "To address increasing life expectancy and strained pension systems, governments propose raising the retirement age. While some see it as necessary, others worry about its impact on older workers' health and job security.",
            "claim": "Raising the retirement age addresses pension sustainability but poses challenges for older workers.",
            "discussion points": [
                "Health implications of working into old age.",
                "Economic sustainability of current pension systems.",
                "Fairness for workers in physically demanding jobs.",
                "Potential for age discrimination in the workplace.",
                "Alternatives like partial retirement or flexible pension contributions."
            ]
        }
    }
}
