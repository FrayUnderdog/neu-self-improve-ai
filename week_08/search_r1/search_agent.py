import json
import re
import time
from pathlib import Path

from vllm import LLM, SamplingParams

from dataset import load_bamboogle
from metrics import exact_match


MODELS = {
    algorithm: (
        "PeterJinGo/SearchR1-nq_hotpotqa_train-"
        f"qwen2.5-3b-it-em-{algorithm}-v0.2"
    )
    for algorithm in ["grpo", "ppo"]
}

MAX_SEARCHES = 4
MAX_RESPONSE_TOKENS = 500
MAX_OBS_TOKENS = 500

ACTION_PATTERN = re.compile(
    r"<(search|answer)>(.*?)</\1>",
    re.DOTALL,
)


def build_prompt(tokenizer, question):
    instruction = (
        "Answer the given question. "
        "Before taking an action, reason inside "
        "<think> and </think> tags. "
        "If external knowledge is needed, issue a query "
        "inside <search> and </search> tags. "
        "The search engine returns relevant passages "
        "inside <information> and </information> tags. "
        "Reason again after receiving new information. "
        "You may search multiple times. "
        "When ready, return a short final answer "
        "inside <answer> and </answer> tags. "
        "Return only the short answer, not a full sentence. "
        "Example: <answer>Beijing</answer>. "
        "Use the exact opening and closing tags. "
        f"Question: {question.strip()}\n"
    )

    return tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )


def parse_action(text):
    match = ACTION_PATTERN.search(text)

    if match is None:
        return None, None

    action = match.group(1)
    value = match.group(2).strip()

    if not value:
        return None, None

    return action, value


def format_observation(tokenizer, documents):
    passages = []

    for rank, hit in enumerate(documents, 1):
        contents = hit["document"]["contents"]

        title, _, body = contents.partition("\n")

        passages.append(
            f"Doc {rank}(Title: {title}) {body}"
        )

    text = "\n".join(passages)

    tokens = tokenizer.encode(
        text,
        add_special_tokens=False,
    )

    text = tokenizer.decode(
        tokens[:MAX_OBS_TOKENS],
        skip_special_tokens=True,
    )

    return f"<information>{text}</information>\n\n"


def run_batch(llm, retriever, records):
    tokenizer = llm.get_tokenizer()

    params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_RESPONSE_TOKENS,
        stop=[
            "</search>",
            "</answer>",
            "<information>",
        ],
        include_stop_str_in_output=True,
    )

    states = []

    for row in records:
        states.append({
            **row,
            "prompt": build_prompt(
                tokenizer, row["question"]
            ),
            "prediction": "",
            "search_count": 0,
            "trace": [],
            "status": "running",
        })

    # Four search rounds, plus one final generation.
    for turn in range(MAX_SEARCHES + 1):
        active = [
            state for state in states
            if state["status"] == "running"
        ]

        if not active:
            break

        outputs = llm.generate(
            [state["prompt"] for state in active],
            params,
            use_tqdm=False,
        )

        pending = []
        queries = []

        for state, output in zip(active, outputs):
            text = output.outputs[0].text

            state["prompt"] += text

            action, value = parse_action(text)

            state["trace"].append({
                "turn": turn,
                "type": "generation",
                "text": text,
            })

            if action == "answer":
                state["prediction"] = value
                state["status"] = "answered"

            elif action == "search":
                if state["search_count"] >= MAX_SEARCHES:
                    state["status"] = "search_budget_exceeded"
                    continue

                pending.append(state)
                queries.append(value)

            else:
                state["status"] = "invalid_or_incomplete_output"

        if pending:
            print(
                f"Turn {turn}: retrieving "
                f"{len(queries)} queries",
                flush=True,
            )

            # One batched remote call to the CPU retriever.
            results = retriever.search.remote(queries)

            assert len(results) == len(pending)

            for state, query, docs in zip(
                pending, queries, results
            ):
                observation = format_observation(
                    tokenizer, docs
                )

                state["prompt"] += observation
                state["search_count"] += 1

                state["trace"].append({
                    "turn": turn,
                    "type": "search",
                    "query": query,
                    "documents": docs,
                    "observation": observation,
                })

    for state in states:
        if state["status"] == "running":
            state["status"] = "max_turns_reached"

        state["exact_match"] = (
            exact_match(
                state["prediction"],
                state["answers"],
            )
            if state["status"] == "answered"
            else 0
        )

        # The trace already preserves generated text
        # and retrieval observations.
        state.pop("prompt")

    return states


def evaluate(
    retriever,
    algorithm="grpo",
    limit=5,
    batch_size=16,
):
    model_id = MODELS[algorithm]

    records = load_bamboogle()

    if limit > 0:
        records = records[:limit]

    print("Model:", model_id)
    print("Questions:", len(records))

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.8,
        enforce_eager=True,
        seed=42,
    )

    results = []

    start = time.perf_counter()

    for offset in range(0, len(records), batch_size):
        batch = records[offset:offset + batch_size]

        results.extend(
            run_batch(llm, retriever, batch)
        )

        correct = sum(
            r["exact_match"] for r in results
        )

        print(
            f"Progress: {len(results)}/{len(records)}"
            f" | Correct: {correct}",
            flush=True,
        )

    elapsed = time.perf_counter() - start

    correct = sum(r["exact_match"] for r in results)

    answered = sum(
        r["status"] == "answered"
        for r in results
    )

    search_calls = sum(
        r["search_count"] for r in results
    )

    summary = {
        "method": f"search_r1_{algorithm}",
        "checkpoint_type": "official",
        "model": model_id,
        "dataset": "Bamboogle",
        "total": len(results),
        "correct": correct,
        "exact_match": correct / len(results),
        "answered": answered,
        "answer_rate": answered / len(results),
        "search_calls": search_calls,
        "average_searches": search_calls / len(results),
        "elapsed_seconds": elapsed,
        "max_searches": MAX_SEARCHES,
        "max_response_tokens": MAX_RESPONSE_TOKENS,
        "max_observation_tokens": MAX_OBS_TOKENS,
        "max_model_len": 8192,
        "temperature": 0.0,
        "retrieval_top_k": 3,
        "batch_size": batch_size,
    }

    suffix = "full" if limit == 0 else f"sample-{limit}"

    output_dir = Path(
        f"/data/search_r1/{algorithm}-{suffix}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for row in results:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))

    return summary
