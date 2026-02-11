import google.generativeai as genai
import os

# Use the key from app.py (hardcoded for now to match)
GENAI_API_KEY = "AIzaSyDRWkhevvUHlYs9yBmXei6T9DqxCmp0B7U"
genai.configure(api_key=GENAI_API_KEY)

print("Listing available models...")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(m.name)
except Exception as e:
    print(f"Error listing models: {e}")
