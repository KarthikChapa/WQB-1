import os
import json
from utils.llm_client import create_structured_chat_completion
from utils.alpha_store import record_generated_alpha


# Assuming the initialization of LlamaParse, Groq, and LLMs is done similarly as in distill_alphas.py


def load_dataset_knowledge_base():
    knowledge_base_path = os.path.join("knowledge_base", "dataset_families.json")
    if os.path.exists(knowledge_base_path):
        with open(knowledge_base_path, "r", encoding="utf-8") as file:
            return json.load(file)

    fallback_path = os.path.join("utils", "BrainKnowledgebaseSyntax", "datasets_usa.md")
    with open(fallback_path, "r", encoding="utf-8", errors="ignore") as file:
        return {"fallback_markdown": file.read()}


def generate_dataset_prompt(alphas, max_tokens=50000):
    table = json.dumps(load_dataset_knowledge_base(), indent=2, ensure_ascii=False)

    truncated_alphas = truncate_alphas(
        [alpha["description"] for alpha in alphas], max_tokens - 1000
    )  # Reserve tokens for the prompt

    prompt = f"""
    You are an AI assistant tasked with analyzing a trading strategy and providing ONLY a JSON list of datasets from a predefined list that are relevant to the strategy. Your task is to thoroughly review the strategy provided below, delineated by [ALPHA]:

    [ALPHA]
    {truncated_alphas}
    [ALPHA]

    Here is the structured dataset knowledge base you can choose from:
    {table}

    Please provide your analysis in a clear and structured manner, as ONLY a JSON list (in the format {'{"field": "field", "description": "description", "dataset": "dataset"}'}, in the following way ONLY:
    - Have a maximum of 10-15 most relevant datasets, and minimize redundant datasets.
    - The datasets should be directly related to the strategy's implementation or testing - look for financial keywords.
    - For each strategy, identify and list the datasets that are relevant based on the strategy's description.
    - Include datasets that could be used to implement or test the strategy, focusing on the data inputs or signals mentioned.
    - If a strategy does not require specific datasets or if the relevance is unclear, you may omit it from your response.

    Remember, the goal is to use the extracted datasets as inputs for generating alpha expressions. So, aim to provide a comprehensive and actionable summary that captures the essential datasets present in the strategy descriptions.

    Please write the JSON list ONLY below:
    """
    return prompt.strip()


def truncate_alphas(alphas, max_tokens):
    truncated_alphas = []
    token_count = 0

    for alpha in alphas:
        alpha_tokens = len(alpha.split())
        if token_count + alpha_tokens <= max_tokens:
            truncated_alphas.append(alpha)
            token_count += alpha_tokens
        else:
            remaining_tokens = max_tokens - token_count
            truncated_alpha = " ".join(alpha.split()[:remaining_tokens])
            truncated_alphas.append(truncated_alpha)
            break

    return "\n".join(truncated_alphas)


def find_datasets_from_alphas(alphas):
    # appended_alphas = []
    # for alpha in alphas:
    #     prompt = generate_dataset_prompt([alpha])
    #     res = random.choice(llms).chat.completions.create(messages=[{"role": "user", "content": prompt}], model="mistralai/Mixtral-8x22B-Instruct-v0.1",
    #                                            response_format={"type": "json_object"},
    #                                            tool_choice="auto",
    #                                            temperature=0.2,
    #                                            max_tokens=1500)
    #     json_text = (res.choices[0].message.content)
    #     substring = json_text[json_text.find("["):json_text.rfind("]") + 1]
    #     datasets =  json.loads(substring,strict=False)
    #     print("Datasets Found")
    #     print(substring)
    #     alphak = alpha
    #     alphak["datasets"] = datasets
    #     appended_alphas.append(alphak)
    # return appended_alphas
    return alphas


def generate_code_prompt(alphas, max_tokens=50000):
    with open(
        os.path.join("utils", "BrainKnowledgebaseSyntax", "syntax.md"),
        "r",
        errors="ignore",
        encoding="utf-8",
    ) as f:
        syntax = f.read()

    table = json.dumps(load_dataset_knowledge_base(), indent=2, ensure_ascii=False)

    prompt = f"""
    You are an AI assistant tasked with analyzing a trading strategy and providing ONLY a JSON object with the code to the alpha in WorldQuant Fast Expression Language. Your task is to thoroughly review the strategies provided below, delineated by [ALPHA]:

    [ALPHA]
    {alphas[0]}
    [ALPHA]

    IMPORTANT: Here is the structured dataset knowledge base you are allowed to use:
    {table}

    Here is an overview of the operators of the language you have to use:
    {syntax}

    Please provide your code, as ONLY a JSON object (in the format {'{"code": "<your code>"}'}, in the following way ONLY:
    - Use the relevant datasets I have given you as part of the alpha. However, only use the datasets you need. Remember, keep the alpha simple and use only the operators and dataset you need.
    - VERY IMPORTANT: ONLY use the given datasets as variables. No other variables are allowed.
    - In simple terms, BRAIN platform uses an Alpha to create a vector of weights, with each weight corresponding to one of the stocks in the selected universe. This creates a portfolio for each day in the simulation period, which can then be used to calculate that day's Profit and Loss (PnL).

    Please write the JSON with the code ONLY below:
    """
    return prompt.strip()


def create_code_from_alphas(alphas):
    appended_alphas = []
    for alpha in alphas:
        prompt = generate_code_prompt([alpha])
        datasets = create_structured_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            expected="object",
            response_format={"type": "json_object"},
            tool_choice="auto",
            temperature=0.13,
            max_tokens=1000,
        )
        print("Code Generated")
        print(datasets)
        if not isinstance(datasets, dict) or "code" not in datasets:
            print("Error in JSON")
            continue
        alphak = alpha
        alphak["code"] = datasets["code"]
        appended_alphas.append(alphak)
        source_path = alpha.get("source_path") or alpha.get("trading_strategy") or "unknown"
        record_generated_alpha(source_path, alphak, "code_from_alpha")
    return appended_alphas
