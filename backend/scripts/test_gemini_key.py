import os
import httpx
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY", "").strip("\"'")

url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
r = httpx.get(url, timeout=10.0)
print(f"ListModels status: {r.status_code}")
if r.status_code == 200:
    models = r.json().get("models", [])
    print("Available models supporting generateContent:")
    for m in models:
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" in methods:
            print(f" - {m.get('name')} ({m.get('displayName')})")
else:
    print(r.text)
