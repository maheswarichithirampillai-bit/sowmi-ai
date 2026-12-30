import os
import gradio as gr
from huggingface_hub import InferenceClient

# Get Hugging Face token from Render Environment
HF_TOKEN = os.getenv("HF_TOKEN")

# Connect to Hugging Face
client = InferenceClient(
    api_key=HF_TOKEN,
    provider="auto"
)


def chat(message, history):

    if not HF_TOKEN:
        return "Please configure the HF_TOKEN secret in Render."

    messages = [
        {
            "role": "system",
            "content": """
You are Sowmi AI, an intelligent and friendly AI assistant.

You understand Tamil and English.
Always reply in the same language the user uses.
If the user speaks Tamil, reply in simple natural Tamil.
If the user speaks English, reply in clear English.

Explain science, maths, technology, coding and general knowledge.
Give accurate, helpful and easy-to-understand answers.
Be polite and friendly.
"""
        }
    ]

    # Add previous conversation
    for item in history:
        if item.get("role") in ["user", "assistant"]:
            messages.append({
                "role": item["role"],
                "content": item["content"]
            })

    # Add current message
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

    except Exception as e:
        print(
            "Sowmi AI API error:",
            type(e).__name__,
            str(e),
            flush=True
        )

        return "Sorry! Sowmi AI is temporarily unavailable. Please try again."


# Create chatbot
demo = gr.ChatInterface(
    fn=chat,
    title="✨ Sowmi AI",
    description="Your friendly AI assistant!"
)

# Start server on Render
demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)
