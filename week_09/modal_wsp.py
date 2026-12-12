import json
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent
# Version pins are generated from the Week 7 experiment configuration.
TORCH_VERSION = '2.15.0+cpu'
GYM_VERSION = '1.4.0'
app = modal.App("leo-info7375-week09-wsp")
volume = modal.Volume.from_name("leo-info7375-week09-wsp", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("gymnasium==" + GYM_VERSION)
    .env({"PYTHONPATH": "/app"})
    .add_local_file(ROOT / "wsp/ppo_core.py", "/app/ppo_core.py")
    .add_local_file(ROOT / "wsp/ppo_baselines.py", "/app/ppo_baselines.py"))

@app.function(image=image, cpu=2, memory=4096, timeout=14400, volumes={"/wsp": volume})
def baseline(smoke: bool = False):
    from ppo_baselines import run_all
    return run_all(Path("/wsp/smoke" if smoke else "/wsp/baselines"), smoke, volume.commit)

# BEGIN ASTRA EVALUATION
astra_image = (image
    .add_local_file(ROOT / "wsp/astra_eval.py", "/app/astra_eval.py")
    .add_local_dir(ROOT / "results/part3/astra", "/app/astra_inputs"))

@app.function(image=astra_image, cpu=2, memory=4096, timeout=1800, volumes={"/wsp": volume})
def evaluate_astra():
    from astra_eval import run
    return run(Path("/wsp/baselines"), Path("/app/astra_inputs"), Path("/wsp/astra-eval"), volume.commit)
# END ASTRA EVALUATION

# BEGIN WEIGHT EVALUATION
weight_eval_image = (image
    .add_local_file(ROOT / "wsp/weight_eval.py", "/app/weight_eval.py")
    .add_local_dir(ROOT / "results/part3/weight-generation", "/app/weight_inputs"))

@app.function(image=weight_eval_image, cpu=2, memory=4096, timeout=1800, volumes={"/wsp": volume})
def evaluate_weights():
    from weight_eval import run
    return run(Path("/wsp/baselines"), Path("/app/weight_inputs"), Path("/wsp/weight-eval"), volume.commit)
# END WEIGHT EVALUATION
