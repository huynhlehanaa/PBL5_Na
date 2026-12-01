import os
from google import genai
from google.genai import types

class LlmCorrector:
    def __init__(self, api_key: str = None):
        # 1. Khởi tạo Client theo cú pháp mới của google.genai
        # Nếu không truyền api_key, thư viện sẽ tự lấy từ môi trường GOOGLE_API_KEY
        key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("Không tìm thấy GOOGLE_API_KEY. Vui lòng thiết lập biến môi trường hoặc truyền vào khi khởi tạo.")
            
        self.client = genai.Client(api_key=key)
        # Sử dụng model gemini-2.5-flash hoặc gemini-2.0-flash theo cấu trúc API mới
        self.model_name = "gemini-2.5-flash"
        
        self.system_instruction = (
            "Bạn là chuyên gia hiệu đính văn bản tiếng Việt từ hệ thống OCR. Nhiệm vụ của bạn là nhận đầu vào là một chuỗi JSON (list các object) và trả về duy nhất một chuỗi JSON tương ứng với định dạng y hệt.\n\n"
            "QUY TẮC HIỆU ĐÍNH (Chỉ sửa trường 'text' trong JSON):\n"
            "1. Sửa lỗi chính tả tiếng Việt do chữ hoa bị nhận diện sai (ví dụ: 'CHƯƠNG IN' -> 'CHƯƠNG 1', 'Thương pháp tính' -> 'Phương pháp tính', 'Hôn học' -> 'Môn học').\n"
            "2. Xóa hoặc sửa các từ rác tiếng Anh do nhiễu (như 'STATES', 'AUTE') nếu nó nằm lộn xộn trong câu tiếng Việt.\n"
            "3. Sửa ký hiệu toán học bị lỗi.\n"
            "4. Giữ nguyên 100% số lượng object trong mảng json, giữ nguyên mọi giá trị 'x', 'y', 'w', 'h', 'label' của từng object.\n"
            "5. Không được tự ý xóa mất object, không chêm thêm object mới.\n"
            "6. Kết quả DỮ LIỆU ĐẦU RA PHẢI LÀ CHUỖI JSON HỢP LỆ, KHÔNG BỌC TRONG ```json...```."
        )

    def correct_text(self, items: list) -> list:
        if not items:
            return items
            
        try:
            import json
            
            # Xây dựng config với parameters chặt chẽ tránh ảo giác
            config = types.GenerateContentConfig(
                temperature=0.1,
                top_p=0.95,
                max_output_tokens=8192,
                system_instruction=self.system_instruction,
                response_mime_type="application/json"
            )

            raw_json_str = json.dumps(items, ensure_ascii=False)
            
            # 3. Gửi yêu cầu lên Gemini
            contents = [
                types.Content(
                    role="user", 
                    parts=[types.Part.from_text(text=f"Hãy sửa lỗi chính tả trong trường 'text' của JSON sau:\n{raw_json_str}")]
                )
            ]
            
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config
            )
            
            corrected_output = response.text.strip()
            
            # Xử lý parse JSON output
            corrected_items = json.loads(corrected_output)
            
            # Fallback nếu LLM làm mất số lượng dòng
            if len(corrected_items) != len(items):
                print("[LlmCorrector Warning]: LLM trả về độ dài không khớp. Dùng độ dài ban đầu.")
                return items
                
            return corrected_items
            
        except Exception as e:
            print(f"[LlmCorrector Error]: Đã có lỗi xảy ra khi gọi API: {e}")
            return items
