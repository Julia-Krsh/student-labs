import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1",
                api_key=os.getenv("LLM_API_KEY", "ollama"))
model = os.environ.get("LLM_MODEL", "qwen2.5:7b")

resp = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Покажи сведения об инциденте INC-101."}],
    tools=[{"type": "function", "function": {
        "name": "get_incident",
        "description": "Прочитать учебный инцидент по ID",
        "parameters": {"type": "object",
                       "properties": {"incident_id": {"type": "string"}},
                       "required": ["incident_id"], "additionalProperties": False}}}],
    tool_choice="auto",
)
msg = resp.choices[0].message
print("tool_calls:", msg.tool_calls)
print("content:", msg.content)
