from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parent
app=modal.App('leo-info7375-week09-wsp-trainer')
cache=modal.Volume.from_name('leo-info7375-hf-cache')
volume=modal.Volume.from_name('leo-info7375-week09-wsp')
image=(modal.Image.from_registry('nvidia/cuda:13.1.1-devel-ubuntu24.04',add_python='3.12')
       .apt_install('libnuma1')
       .pip_install_from_requirements(str(ROOT/'requirements.txt'))
       .env({'HF_HOME':'/cache/huggingface','PYTHONPATH':'/app'})
       .workdir('/app')
       .pip_install('gymnasium==1.4.0')
       .add_local_file(ROOT/'wsp/wsp_tasks.py','/app/wsp_tasks.py')
       .add_local_file(ROOT/'wsp/wsp_train.py','/app/wsp_train.py'))

@app.function(image=image,cpu=2,memory=8192,timeout=600)
def check():
    from wsp_tasks import smoke
    from wsp_train import math_smoke
    smoke(); math_smoke()
    return 'WSP CPU checks passed'

@app.function(image=image,gpu='A100',cpu=4,memory=32768,timeout=3600,volumes={'/cache':cache,'/wsp':volume})
def train(steps:int=1,run_name:str='ppo-wsp-1'):
    import re
    from wsp_train import train as run
    assert re.fullmatch(r'[A-Za-z0-9_-]+',run_name)
    return run(steps,Path('/wsp/trainer')/run_name,volume.commit)
