import os
import json
from google import genai
from google.genai import types
from deep_translator import GoogleTranslator
from dotenv import load_dotenv

load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

client = None
if GEMINI_KEY:
    try:
        client = genai.Client(api_key=GEMINI_KEY)
    except Exception as e:
        print(f"[Gemini Init Error]: {e}")

def run_translate(texts: list, target_language: str):
    if not texts:
        return [], "none"

    # 1. Thử dịch bằng Gemini với định dạng JSON có cấu trúc
    if client:
        try:
            prompt = (
                f"You are a professional comic translator. Translate the following list of dialogue texts to language code '{target_language}'. "
                f"Keep the context natural and preserve comic tone. "
                f"Return ONLY a JSON array of strings with the exact same length ({len(texts)} items).\n\n"
                f"Original texts: {json.dumps(texts, ensure_ascii=False)}"
            )

            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )

            translated_texts = json.loads(response.text)
            if isinstance(translated_texts, list) and len(translated_texts) == len(texts):
                return translated_texts, "gemini-2.5-flash"
            else:
                print(f"[Gemini Warning]: Mismatched length, falling back...")

        except Exception as e:
            print(f"[Gemini API Error Detail]: {e}")

    # 2. Fallback sang Google Translate Web (Có cơ chế chống in text lỗi)
    print("[Translator]: Using deep-translator fallback...")
    fallback_results = []
    try:
        translator = GoogleTranslator(source='auto', target=target_language)
        for t in texts:
            try:
                res = translator.translate(t)
                # Kiểm tra nếu Google trả về thông báo lỗi 500 HTML thì giữ nguyên text gốc
                if res and "Error 500" not in res and "That's an error" not in res:
                    fallback_results.append(res)
                else:
                    fallback_results.append(t)
            except Exception:
                fallback_results.append(t)

        return fallback_results, "deep-translator (free)"
    except Exception as e:
        print(f"[Fallback Fatal Error]: {e}")
        return texts, "fallback-original"