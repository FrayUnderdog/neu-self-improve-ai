import time

import torch

from transformers import (
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    StopStringCriteria,
)

from search_agent import parse_action


MAX_SEARCHES = 2
MAX_RESPONSE_TOKENS = 256
MAX_OBS_TOKENS = 256
MAX_COMPLETION_TOKENS = 1536


class TurnStop(StoppingCriteria):
    """Track the actual end position of each generated turn."""

    def __init__(self, tokenizer, width, eos_ids):
        self.width = width
        self.eos_ids = eos_ids
        self.lengths = None

        self.detector = StopStringCriteria(
            tokenizer,
            [
                "</search>",
                "</answer>",
                "<information>",
            ],
        )

    def __call__(self, input_ids, scores, **kwargs):
        stopped = self.detector(
            input_ids, scores
        ).reshape(-1)

        for eos_id in self.eos_ids:
            stopped = stopped | (
                input_ids[:, -1] == eos_id
            )

        if self.lengths is None:
            self.lengths = torch.zeros(
                input_ids.shape[0],
                dtype=torch.long,
                device=input_ids.device,
            )

        self.lengths = torch.where(
            (self.lengths == 0) & stopped,
            input_ids.shape[1] - self.width,
            self.lengths,
        )

        return stopped


def encode_observation(tokenizer, documents):
    passages = []

    for rank, hit in enumerate(documents, 1):
        contents = hit["document"]["contents"]

        title, _, body = contents.partition("\n")

        passages.append(
            f"Doc {rank}(Title: {title}) {body}"
        )

    body_ids = tokenizer.encode(
        "\n".join(passages),
        add_special_tokens=False,
    )[:MAX_OBS_TOKENS]

    return (
        tokenizer.encode(
            "<information>",
            add_special_tokens=False,
        )
        + body_ids
        + tokenizer.encode(
            "</information>\n\n",
            add_special_tokens=False,
        )
    )


@torch.no_grad()
def generate_turn(model, tokenizer, contexts):
    device = next(model.parameters()).device

    width = max(map(len, contexts))
    pad_id = tokenizer.pad_token_id

    # Left-pad the input sequences.
    input_ids = torch.tensor([
        [pad_id] * (width - len(ids)) + ids
        for ids in contexts
    ], device=device)

    attention_mask = torch.tensor([
        [0] * (width - len(ids)) + [1] * len(ids)
        for ids in contexts
    ], device=device)

    eos_ids = model.generation_config.eos_token_id

    if eos_ids is None:
        eos_ids = [tokenizer.eos_token_id]
    elif isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    stopper = TurnStop(
        tokenizer, width, eos_ids
    )

    config = GenerationConfig(
        max_new_tokens=MAX_RESPONSE_TOKENS,
        do_sample=False,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        use_cache=True,
        pad_token_id=pad_id,
        eos_token_id=eos_ids,
    )

    generated = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        generation_config=config,
        stopping_criteria=StoppingCriteriaList(
            [stopper]
        ),
    )

    tokens = generated[:, width:].cpu().tolist()

    lengths = (
        stopper.lengths.cpu().tolist()
        if stopper.lengths is not None
        else [0] * len(tokens)
    )

    return [
        ids[:length] if length > 0 else ids
        for ids, length in zip(tokens, lengths)
    ]


def make_rollout_func(retriever):

    def rollout_func(prompts, trainer):
        start = time.perf_counter()

        tokenizer = trainer.processing_class

        model = trainer.accelerator.unwrap_model(
            trainer.model
        )

        group_size = trainer.num_generations

        # In the installed TRL version, the training
        # sampler already repeats each prompt.
        assert len(prompts) % group_size == 0

        for i in range(0, len(prompts), group_size):
            group = prompts[i:i + group_size]

            assert all(p == group[0] for p in group), (
                "Unexpected GRPO prompt grouping"
            )

        prompt_ids = [
            tokenizer.encode(
                prompt,
                add_special_tokens=False,
            )
            for prompt in prompts
        ]

        states = [
            {
                "completion": [],
                "mask": [],
                "answer": "",
                "searches": 0,
                "done": False,
            }
            for _ in prompts
        ]

        feedback_ids = tokenizer.encode(
            "\n\nInvalid action. "
            "Use <search>query</search> or "
            "<answer>short answer</answer>.\n\n",
            add_special_tokens=False,
        )

        was_training = model.training
        model.eval()

        try:
            for turn in range(MAX_SEARCHES + 1):
                active = [
                    i for i, state in enumerate(states)
                    if not state["done"]
                ]

                if not active:
                    break

                contexts = [
                    prompt_ids[i]
                    + states[i]["completion"]
                    for i in active
                ]

                outputs = generate_turn(
                    model,
                    tokenizer,
                    contexts,
                )

                pending = []
                queries = []

                for i, tokens in zip(active, outputs):
                    state = states[i]

                    # Generated tokens participate in loss.
                    state["completion"].extend(tokens)
                    state["mask"].extend(
                        [1] * len(tokens)
                    )

                    text = tokenizer.decode(
                        tokens,
                        skip_special_tokens=True,
                    )

                    action, value = parse_action(text)

                    if action == "answer":
                        state["answer"] = value
                        state["done"] = True

                    elif (
                        action == "search"
                        and turn < MAX_SEARCHES
                        and state["searches"] < MAX_SEARCHES
                    ):
                        pending.append(i)
                        queries.append(value)

                    elif turn < MAX_SEARCHES:
                        # External feedback is not a policy action.
                        state["completion"].extend(
                            feedback_ids
                        )
                        state["mask"].extend(
                            [0] * len(feedback_ids)
                        )

                    else:
                        state["done"] = True

                if queries:
                    documents = retriever.search.remote(
                        queries
                    )

                    assert len(documents) == len(pending)

                    for i, docs in zip(pending, documents):
                        state = states[i]

                        observation = encode_observation(
                            tokenizer, docs
                        )

                        # Retrieved tokens remain in context
                        # but must not contribute to policy loss.
                        state["completion"].extend(
                            observation
                        )
                        state["mask"].extend(
                            [0] * len(observation)
                        )

                        state["searches"] += 1

        finally:
            model.train(was_training)

        for state in states:
            assert len(state["completion"]) == len(
                state["mask"]
            )

            assert 0 < len(state["completion"]) <= (
                MAX_COMPLETION_TOKENS
            )

            assert sum(state["mask"]) > 0

        model_tokens = sum(
            sum(s["mask"]) for s in states
        )

        environment_tokens = sum(
            len(s["mask"]) - sum(s["mask"])
            for s in states
        )

        print(
            "ROLLOUT"
            f" | step={trainer.state.global_step}"
            f" | trajectories={len(states)}"
            f" | searches={sum(s['searches'] for s in states)}"
            f" | answered={sum(bool(s['answer']) for s in states)}"
            f" | model_tokens={model_tokens}"
            f" | environment_tokens={environment_tokens}"
            f" | seconds={time.perf_counter() - start:.2f}",
            flush=True,
        )

        return {
            "prompt_ids": prompt_ids,
            "completion_ids": [
                s["completion"] for s in states
            ],
            "env_mask": [
                s["mask"] for s in states
            ],
            "logprobs": None,
            "final_answer": [
                s["answer"] for s in states
            ],
            "search_count": [
                s["searches"] for s in states
            ],
        }

    return rollout_func
