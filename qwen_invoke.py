import modal

# -----------------------------
# Build Modal Image
# -----------------------------
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "sentencepiece",  # needed for Qwen tokenizer
    )
)

app_name = "qwen-gpu-snapshot"
app = modal.App(app_name, image=image)

snapshot_key = "v1"  # bump this to invalidate cached snapshot

# -----------------------------
# Import inside snapshot context
# -----------------------------
with image.imports():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer


# -----------------------------
# Qwen Model Snapshot Class
# -----------------------------
@app.cls(
    gpu="L40S",
    cpu=1,
    memory="1Gi",
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    scaledown_window=2,
)
class SnapshotQwen:
    @modal.enter(snap=True)
    def load(self):
        print("Loading Qwen model onto GPU...")
        model_name = "Qwen/Qwen2.5-7B-Instruct"

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
        )
        print(f"Snapshotting {snapshot_key}")

    @modal.method()
    def chat(
        self,
        prompt: str,
        system_message: str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    ) -> str:
        # prepare messages in chat format
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ]

        # apply chat template
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        # generate response
        output_ids = self.model.generate(**inputs, max_new_tokens=512)
        generated_ids = [
            o[len(i) :] for i, o in zip(inputs.input_ids, output_ids)
        ]
        response = self.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        return response


# -----------------------------
# Run Locally after Deployment
# -----------------------------
if __name__ == "__main__":
    import concurrent.futures
    import time

    SnapshotQwen = modal.Cls.from_name(app_name, "SnapshotQwen")
    qwen = SnapshotQwen()

    try:

        start = time.time()
        print("Calling Modal Qwen function...")
        response = qwen.chat.remote("What is the capital of France?")
        print("Response:", response)
        print(f"Time taken for first call: {time.time() - start:.2f} seconds")

        # emulating 
    except modal.exception.NotFoundError:
        raise Exception(
            f"To enable GPU snapshots, first deploy with: modal deploy {__file__}"
        )

    prompts = [
        "What is the capital of France?",
        "Explain quantum entanglement in simple terms.",
        "Write a short poem about the ocean.",
    ]

    # def timed_call(prompt):
    #     start = time.time()
    #     response = qwen.chat.remote(prompt)
    #     elapsed = time.time() - start
    #     return prompt, response, elapsed

    # # Run 5 calls concurrently
    # with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    #     futures = [executor.submit(timed_call, p) for p in prompts]

    #     for future in concurrent.futures.as_completed(futures):
    #         prompt, response, elapsed = future.result()
    #         print(f"\nPrompt: {prompt}")
    #         print(f"Response: {response[:200]}...")  # trim long responses
    #         print(f"Time taken: {elapsed:.2f} seconds")

