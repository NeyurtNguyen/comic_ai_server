from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image

from modules.ocr import run_ocr
from modules.inpaint import run_inpaint
from modules.translate import run_translate
from modules.typeset import run_typeset

app = FastAPI(title="Comic AI Translator Server")

@app.post("/translate")
async def translate_endpoint(
    image: UploadFile = File(...),
    target_language: str = Form(...),
    image_id: str = Form(...)
):
    try:
        # 1. Đọc ảnh từ request
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_cv2 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img_cv2 is None:
            return JSONResponse(content={
                "success": False,
                "error": "File ảnh không hợp lệ hoặc bị hỏng."
            })

        # BƯỚC 1: OCR
        boxes_data = run_ocr(img_cv2)
        if not boxes_data:
            return JSONResponse(content={
                "success": False,
                "error": "Không phát hiện được chữ trong ảnh."
            })

        # Tách text gốc ra mảng riêng
        original_texts = [item["text"] for item in boxes_data]

        # BƯỚC 2: Inpaint (Xoá chữ)
        inpainted_cv2 = run_inpaint(img_cv2, boxes_data)

        # BƯỚC 3: Translate
        translated_texts, engine_used = run_translate(original_texts, target_language)

        # BƯỚC 4: Typeset
        # Chuyển OpenCV Image (BGR) sang PIL Image (RGB)
        inpainted_rgb = cv2.cvtColor(inpainted_cv2, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(inpainted_rgb)
        
        final_pil_img = run_typeset(pil_img, boxes_data, translated_texts)

        # BƯỚC 5: Trả kết quả (Encode Base64)
        buffered = BytesIO()
        final_pil_img.save(buffered, format="PNG")
        img_base64_str = base64.b64encode(buffered.getvalue()).decode('utf-8')

        return {
            "success": True,
            "source_language": "auto", # Paddle OCR đa ngôn ngữ nên lấy auto. Nếu cần chính xác có thể dùng thư viện langdetect trên original_texts
            "translated_image_base64": img_base64_str,
            "metadata": {
                "image_id": image_id,
                "ocr_blocks": len(boxes_data),
                "translation_engine": engine_used
            }
        }

    except Exception as e:
        # Bắn lỗi 500 để Laravel tự động retry theo cơ chế bạn đã set
        print(f"System Error: {e}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": f"Internal Server Error: {str(e)}"}
        )