# Qwen 2.5 (7B) on Modal with GPU Snapshots 🚀

This repo shows how to deploy [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) on [Modal](https://modal.com/) with **GPU memory snapshots**.
Snapshots let you load the model once, capture it in GPU VRAM, and reuse instantly across calls — saving cold start time and scaling efficiently.

---

## 1. Prerequisites

1. Go to [modal.com](https://modal.com)
2. Create a free account
3. Add a credit card to **unlock the free trial credits**

---

## 2. Setup Local Environment

We recommend using a virtual environment:

```bash
# create venv
python3 -m venv .venv
source .venv/bin/activate  # (Linux / macOS)
.venv\Scripts\activate     # (Windows)

# install Modal SDK
pip install modal
```

---

## 3. Authenticate Modal

Run the setup command:

```bash
modal setup
```

This will open a browser window where you log into your Modal account and authenticate your CLI.

---

## 4. Files

* **`qwen_invoke.py`** → contains the Modal deployment code (Qwen model with GPU snapshots)
* **`modal_invoke.py`** → local test runner that invokes the deployed class and emulates concurrent calls

---

## 5. Deploy Qwen to Modal

Deploy the app:

```bash
modal deploy qwen_invoke.py
```

This step uploads the code to Modal and builds the container image with all dependencies.
On first run it will take several minutes (model + deps download).
Later deployments are faster.

---

## 6. Invoke and Test

After deployment, test locally by calling the remote class:

```bash
python modal_invoke.py
```

This will:

* Emulate **3 concurrent calls** to Qwen running on GPU in Modal
* Print response (trimmed) + **time taken for each call separately**

Example output:

```
Prompt: What is the capital of France?
Response: The capital of France is Paris.
Time taken: 1.23 seconds

Prompt: Write a short poem about the ocean.
Response: ...
Time taken: 1.45 seconds
```

---

## 7. Notes

* The first call after deployment may take longer (**cold start**).
* Once snapshotted, subsequent calls reuse GPU memory, giving near-instant responses.
* You can scale beyond 3 concurrent calls — Modal will autoscale replicas for you.

---

## 8. Cleanup

When you’re done, you can stop/delete the app from the Modal dashboard or via CLI:

```bash
modal app stop qwen-gpu-snapshot
```