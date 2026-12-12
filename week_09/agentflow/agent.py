import re
import json

from contextlib import nullcontext

from prompts import (
    PLANNER_PROMPT,
    EXECUTOR_SEARCH_PROMPT,
    EXECUTOR_REASON_PROMPT,
    VERIFIER_PROMPT,
    GENERATOR_PROMPT,
)


MAX_TURNS = 3


def build_context(question, memory):
    return (
        f"Question: {question}\n\n"
        f"Memory:\n"
        f"{json.dumps(memory, ensure_ascii=False)}"
    )


def parse_plan(text):
    match = re.fullmatch(
        r"(SEARCH|REASON)\s*:\s*(.+)",
        text.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    )

    if not match:
        return None, ""

    return (
        match.group(1).upper(),
        match.group(2).strip(),
    )


class AgentFlow:

    def __init__(
        self,
        generate,
        search,
        max_turns=MAX_TURNS,
    ):
        self.generate = generate
        self.search = search
        self.max_turns = max_turns

    def planner(self, question, memory, sample):
        return self.generate(
            system=PLANNER_PROMPT,
            content=build_context(question, memory),
            role="planner",
            max_tokens=96,
            sample=sample,
        )

    def executor(self, question, memory, tool, subgoal):
        context = (
            build_context(question, memory)
            + f"\n\nCurrent sub-goal: {subgoal}"
        )

        if tool == "SEARCH":
            query = self.generate(
                system=EXECUTOR_SEARCH_PROMPT,
                content=context,
                role="executor",
                max_tokens=48,
            )["text"]

            query = query.strip()

            result = self.search(query)

            return {
                "query": query,
                "result": result,
            }

        if tool == "REASON":
            result = self.generate(
                system=EXECUTOR_REASON_PROMPT,
                content=context,
                role="executor",
                max_tokens=192,
            )["text"]

            return {
                "query": None,
                "result": result,
            }

        return {
            "query": None,
            "result": "Invalid planner output.",
        }

    def verifier(self, question, memory):
        result = self.generate(
            system=VERIFIER_PROMPT,
            content=build_context(question, memory),
            role="verifier",
            max_tokens=16,
        )["text"]

        decision = result.strip().upper()

        if decision == "STOP":
            return "STOP"

        return "CONTINUE"

    def generator(self, question, memory):
        return self.generate(
            system=GENERATOR_PROMPT,
            content=build_context(question, memory),
            role="generator",
            max_tokens=64,
        )["text"]

    def solve(self, question, sample=False):
        memory = []
        planner_actions = []

        for turn in range(self.max_turns):

            # 1. Planner chooses a sub-goal and tool.
            plan = self.planner(
                question, memory, sample
            )

            planner_actions.append(plan)

            tool, subgoal = parse_plan(plan["text"])

            # 2. Executor calls the selected tool.
            execution = self.executor(
                question,
                memory,
                tool,
                subgoal,
            )

            # 3. Update shared memory.
            record = {
                "turn": turn + 1,
                "plan": plan["text"],
                "tool": tool,
                "subgoal": subgoal,
                "query": execution["query"],
                "result": execution["result"],
            }

            memory.append(record)

            # 4. Verifier decides whether to continue.
            decision = self.verifier(
                question, memory
            )

            record["verification"] = decision

            if decision == "STOP":
                break

        # 5. Generator produces the final answer.
        answer = self.generator(question, memory)

        return {
            "answer": answer.strip(),
            "trace": memory,
            "planner_actions": planner_actions,
            "turns": len(memory),
            "search_count": sum(
                r["tool"] == "SEARCH"
                for r in memory
            ),
        }


class QwenGenerator:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def __call__(
        self,
        system,
        content,
        role,
        max_tokens,
        sample=False,
    ):
        import torch

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self.model.device)

        # Only the Planner may use the trainable adapter.
        adapter_context = nullcontext()

        if (
            role != "planner"
            and hasattr(self.model, "disable_adapter")
        ):
            adapter_context = self.model.disable_adapter()

        kwargs = {
            "max_new_tokens": max_tokens,
            "do_sample": sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

        if sample:
            kwargs.update({
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
            })

        with adapter_context, torch.no_grad():
            output = self.model.generate(
                **inputs,
                **kwargs,
            )

        prompt_ids = inputs["input_ids"][0].tolist()

        completion_ids = output[
            0, len(prompt_ids):
        ].tolist()

        text = self.tokenizer.decode(
            completion_ids,
            skip_special_tokens=True,
        ).strip()

        return {
            "text": text,
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
        }
