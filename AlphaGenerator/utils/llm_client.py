import os
from typing import Any

from dotenv import load_dotenv
from openai import APITimeoutError, OpenAI


load_dotenv()

DEFAULT_OPENROUTER_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "openai/gpt-oss-120b:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-4-31b-it:free",
    "qwen/qwen3-coder:free",
    "openai/gpt-oss-20b:free",
    "meta-llama/llama-3.2-3b-instruct:free",
]


def _split_keys(raw_value: str) -> list[str]:
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def get_model_candidates() -> list[str]:
    openrouter_models = os.getenv("OPENROUTER_MODELS")
    if openrouter_models:
        return _split_keys(openrouter_models)

    primary_model = os.getenv("OPENROUTER_MODEL")
    if primary_model:
        return [primary_model, *DEFAULT_OPENROUTER_MODELS]

    github_model = os.getenv("GITHUB_MODELS_MODEL")
    if github_model:
        return [github_model]

    llm_model = os.getenv("LLM_MODEL")
    if llm_model:
        return [llm_model]

    return DEFAULT_OPENROUTER_MODELS


def build_llm_clients() -> list[OpenAI]:
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if openrouter_key:
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        default_headers = {
            "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", "https://github.com/jdhruv1503/Brainiac"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "Brainiac"),
        }
        return [
            OpenAI(
                api_key=openrouter_key,
                base_url=base_url,
                default_headers=default_headers,
            )
        ]

    github_token = os.getenv("GITHUB_TOKEN") or os.getenv("GITHUB_API_KEY")
    if github_token:
        base_url = os.getenv(
            "GITHUB_MODELS_BASE_URL", "https://models.github.ai/inference"
        )
        return [OpenAI(api_key=github_token, base_url=base_url)]

    deepinfra_keys = _split_keys(os.getenv("DEEPINFRA_API_KEYS", ""))
    if deepinfra_keys:
        base_url = os.getenv("DEEPINFRA_BASE_URL", "https://api.deepinfra.com/v1/openai")
        return [OpenAI(api_key=key, base_url=base_url) for key in deepinfra_keys]

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        return [OpenAI(api_key=openai_key)]

    raise RuntimeError(
        "Set GITHUB_TOKEN for GitHub Models, or provide DEEPINFRA_API_KEYS / OPENAI_API_KEY."
    )


def get_llm_model_name() -> str:
    return get_model_candidates()[0]


def _is_retryable_model_error(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    if status_code in {429, 500, 502, 503, 504}:
        return True

    response = getattr(error, "response", None)
    if response is not None and getattr(response, "status_code", None) in {429, 500, 502, 503, 504}:
        return True

    message = str(error).lower()
    retryable_markers = (
        "unavailable for free",
        "temporarily rate-limited",
        "provider returned error",
        "rate limit",
        "retry later",
    )
    return any(marker in message for marker in retryable_markers)


def create_chat_completion(
    messages: list[dict[str, Any]],
    model_name: str | None = None,
    request_timeout: float = 90.0,
    **kwargs: Any,
):
    clients = build_llm_clients()
    candidate_models = [model_name] if model_name else get_model_candidates()
    kwargs.pop("model", None)
    kwargs.pop("model_name", None)
    last_error: Exception | None = None

    for client in clients:
        for candidate_model in candidate_models:
            try:
                return client.chat.completions.create(
                    model=candidate_model,
                    messages=messages,
                    timeout=request_timeout,
                    **kwargs,
                )
            except (APITimeoutError, TimeoutError):
                last_error = TimeoutError(f"Model {candidate_model} timed out after {request_timeout} seconds")
                continue
            except Exception as error:
                if _is_retryable_model_error(error):
                    last_error = error
                    continue
                raise

    if last_error is not None:
        raise last_error

    raise RuntimeError("No OpenRouter-compatible model call could be completed.")


def create_structured_chat_completion(
    messages: list[dict[str, Any]],
    expected: str,
    request_timeout: float = 90.0,
    **kwargs: Any,
):
    candidate_models = get_model_candidates()
    last_error: Exception | None = None

    for model_name in candidate_models:
        try:
            response = create_chat_completion(
                messages=messages,
                model_name=model_name,
                request_timeout=request_timeout,
                **kwargs,
            )
            message = response.choices[0].message.content or ""
            if expected == "list":
                start_token, end_token = "[", "]"
            else:
                start_token, end_token = "{", "}"

            start_index = message.find(start_token)
            end_index = message.rfind(end_token)
            if start_index == -1 or end_index == -1 or end_index <= start_index:
                last_error = ValueError(f"Model {model_name} returned non-JSON content")
                continue

            structured_text = message[start_index : end_index + 1]
            try:
                return json.loads(structured_text, strict=False)
            except Exception as error:
                last_error = error
                continue
        except Exception as error:
            last_error = error
            continue

    if last_error is not None:
        raise last_error

    raise RuntimeError("No structured OpenRouter-compatible model call could be completed.")
