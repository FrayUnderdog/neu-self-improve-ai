import modal

app = modal.App("week08-smoke-test")

image = modal.Image.debian_slim(
    python_version="3.12"
)


@app.function(
    image=image,
    cpu=1,
    memory=512,
    timeout=60
)
def check_cpu():
    import platform
    import sys

    print("Hello from Modal!")
    print("Python:", sys.version)
    print("Platform:", platform.platform())

    return "CPU test passed"


@app.local_entrypoint()
def main():
    result = check_cpu.remote()
    print(result)
