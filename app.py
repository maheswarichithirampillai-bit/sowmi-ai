import os
import gradio as gr
from huggingface_hub import InferenceClient
HF_TOKEN = os.getenv("HF_TOKEN")

client = InferenceClient(
    api_key=HF_TOKEN,
    provider="auto"
)

def chat(message, history):
    if not HF_TOKEN:
        return "Please configure the HF_TOKEN secret first."

    messages = [
        {
            "role": "system",
            "content": "You are Sowmi AI, a friendly, helpful AI assistant. Answer clearly and politely."
        }
    ]

    for item in history:
        if item.get("role") in ["user", "assistant"]:
            messages.append({
                "role": item["role"],
                "content": item["content"]
            })

    messages.append({
        "role": "user",
        "content": message
    })

    try:
        response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-V3-0324",
            messages=messages,
            max_tokens=512,
            temperature=0.7
        )

        return response.choices[0].message.content

    except Exception:
        return "Sorry! Sowmi AI is temporarily unavailable. Please try again."

demo = gr.ChatInterface(
    fn=chat,
    type="messages",
    title="✨ Sowmi AI",
    description="Your friendly AI assistant!"
)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)
