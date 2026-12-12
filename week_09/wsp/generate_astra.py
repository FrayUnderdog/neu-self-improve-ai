import hashlib
import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

MODEL = "gpt-6-astra"
BASE = Path("results/part3/ppo-baselines")
DEST = Path("results/part3/astra")

ENVS = [
    "CartPole-v1",
    "Acrobot-v1",
    "FrozenLake-v1",
    "CliffWalking-v1",
    "Blackjack-v1",
]

def generate(env):
    folder = DEST / env
    folder.mkdir(parents=True, exist_ok=True)

    raw_path = folder / "response.json"

    if raw_path.exists():
        print("SKIP existing response:", env, flush=True)
        return

    prompt = (BASE / env / "astra_prompt.txt").read_text()

    payload = {
        "model": MODEL,
        "input": prompt,
        "reasoning": {"effort": "high"},
        "max_output_tokens": 16000,
        "tools": [],
        "store": False,
    }

    metadata = {
        "environment": env,
        "requested_model": MODEL,
        "reasoning_effort": "high",
        "max_output_tokens": 16000,
        "tools": [],
        "prompt_sha256": hashlib.sha256(
            prompt.encode()
        ).hexdigest(),
    }

    (folder / "request_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
            "Content-Type": "application/json",
        },
        method="POST",
    )

    print("START:", env, flush=True)
    start = time.perf_counter()

    try:
        with urllib.request.urlopen(request, timeout=1200) as res:
            response = json.load(res)
    except urllib.error.HTTPError as e:
        print(e.read().decode(), flush=True)
        raise

    raw_path.write_text(
        json.dumps(response, indent=2)
    )

    text = "\n".join(
        item["text"]
        for output in response.get("output", [])
        if output.get("type") == "message"
        for item in output.get("content", [])
        if item.get("type") == "output_text"
    )

    (folder / "output.txt").write_text(text)

    print("Model:", response.get("model"))
    print("Status:", response.get("status"))
    print("Usage:", response.get("usage"))
    print("Seconds:", round(time.perf_counter() - start, 2))

    if response.get("status") != "completed":
        raise RuntimeError("Incomplete response; raw response saved")

    weights = json.loads(text)

    assert set(weights) == {
        "network.0.weight",
        "network.0.bias",
        "network.2.weight",
        "network.2.bias",
    }

    (folder / "weights.json").write_text(
        json.dumps(weights, indent=2, allow_nan=False)
    )

    print("DONE:", env, flush=True)


if __name__ == "__main__":
    selected = sys.argv[1:] or ENVS
    assert all(env in ENVS for env in selected)

    for env in selected:
        generate(env)
