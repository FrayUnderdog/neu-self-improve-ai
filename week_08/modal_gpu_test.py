import modal

app = modal.App("week08-gpu-test")

image = modal.Image.debian_slim(
    python_version="3.12"
)


@app.function(
    image=image,
    gpu="B300",
    cpu=1,
    memory=1024,
    timeout=120
)
def check_gpu():
    import subprocess

    result = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True,
        check=True
    )

    print(result.stdout)

    return "GPU test passed"


@app.local_entrypoint()
def main():
    print(check_gpu.remote())
