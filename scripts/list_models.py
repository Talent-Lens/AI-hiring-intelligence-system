# scripts/list_models.py
import os
import sys
import httpx
from dotenv import load_dotenv

# Load .env
load_dotenv()

def list_gemini_models(api_key: str):
    print("=" * 80)
    print("GOOGLE GEMINI AVAILABLE MODELS (https://generativelanguage.googleapis.com/v1beta/models)")
    print("=" * 80)
    url = "https://generativelanguage.googleapis.com/v1beta/models"
    headers = {"x-goog-api-key": api_key}
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, headers=headers)
        if resp.status_code == 200:
            data = resp.json()
            models = data.get("models", [])
            print(f"Total available models: {len(models)}\n")
            flash_candidates = []
            for m in models:
                name = m.get("name", "").replace("models/", "")
                methods = ", ".join(m.get("supportedGenerationMethods", []))
                display = m.get("displayName", "")
                if "generateContent" in methods:
                    print(f"  * {name:<35} | {display:<30}")
                    if "flash" in name.lower():
                        flash_candidates.append(name)
            print("\nRecommended Flash-class candidates for config/llm.yaml:")
            for fc in flash_candidates:
                print(f"    - {fc}")
        else:
            print(f"Failed to query Gemini models: HTTP {resp.status_code} - {resp.text}")
    except Exception as e:
        print(f"Error connecting to Gemini API: {e}")

def list_groq_models(api_key: str):
    print("\n" + "=" * 80)
    print("GROQ CLOUD AVAILABLE MODELS (https://api.groq.com/openai/v1/models)")
    print("=" * 80)
    url = "https://api.groq.com/openai/v1/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, headers=headers)
        if resp.status_code == 200:
            data = resp.json()
            models = data.get("data", [])
            print(f"Total available models: {len(models)}\n")
            for m in models:
                mid = m.get("id", "")
                owned_by = m.get("owned_by", "")
                active = m.get("active", True)
                status = "active" if active else "inactive"
                print(f"  * {mid:<40} | Owned by: {owned_by:<15} | Status: {status}")
        else:
            print(f"Failed to query Groq models: HTTP {resp.status_code} - {resp.text}")
    except Exception as e:
        print(f"Error connecting to Groq API: {e}")

def main():
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if not gemini_key and not groq_key:
        print("Error: Neither GEMINI_API_KEY nor GROQ_API_KEY is configured in your .env file.")
        print("Please configure .env before querying live model endpoints.")
        sys.exit(1)

    if gemini_key:
        list_gemini_models(gemini_key)
    else:
        print("GEMINI_API_KEY is missing in .env. Skipping Gemini model list.")

    if groq_key:
        list_groq_models(groq_key)
    else:
        print("GROQ_API_KEY is missing in .env. Skipping Groq model list.")

if __name__ == "__main__":
    main()
