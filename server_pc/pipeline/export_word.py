import io
import re
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH


HEADING_RE = re.compile(r'^(?:\d+(?:\.\d+)+\.?|CHƯƠNG\b|MỤC\b)', re.IGNORECASE)
# Regex cho heading cấp cao (CHƯƠNG, MỤC) - những cái này mới được căn giữa
MAIN_HEADING_RE = re.compile(r'^(?:CHƯƠNG|MỤC)\b', re.IGNORECASE)

# Các pattern từ rác OCR hallucination — thêm vào đây khi phát hiện pattern mới
_GARBAGE_PATTERNS = [
    re.compile(r'\bSTRINGER\b', re.IGNORECASE),
    re.compile(r'\bSTR\b(?=\s|$)', re.IGNORECASE),
    re.compile(r'\bNULL\b', re.IGNORECASE),
    re.compile(r'\bUNDEFINED\b', re.IGNORECASE),
    # Chuỗi ALL_CAPS >= 6 ký tự không theo sau bởi : hoặc - (không phải nhãn hợp lệ)
    re.compile(r'\b[A-Z]{6,}\b(?!\s*[:\-])'),
]

def _clean_garbage(text: str) -> str:
    """Xóa từ rác OCR khỏi text. Trả về chuỗi rỗng nếu toàn bộ là rác."""
    for pat in _GARBAGE_PATTERNS:
        text = pat.sub('', text)
    return re.sub(r'[ \t]{2,}', ' ', text).strip()

def _is_heading_text(text):
    text = (text or '').strip()
    if not text:
        return False
    return bool(HEADING_RE.match(text)) or text.isupper()

def build_docx_mem(ocr_results: list):
    doc = Document()
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(13)

    for res_idx, res in enumerate(ocr_results):
        items = res.get("content_with_labels", [])
        if not items: continue

        # 1. Gom dòng vật lý an toàn
        items.sort(key=lambda it: (it.get("y",0), it.get("x",0)))
        lines = []
        for it in items:
            h = it.get("h", 20) # Giữ 20 làm giá trị dự phòng nếu dict rỗng
            cy = it.get("y",0) + h / 2.0
            
            # Dùng 30% chiều cao của chính box text đó
            dy = max(8, h * 0.30)  # Tối thiểu 8px dù box nhỏ đến đâu
            
            if lines and abs(cy - lines[-1]["cy"]) < dy:
                lines[-1]["items"].append(it)
                n = len(lines[-1]["items"])
                lines[-1]["cy"] = (lines[-1]["cy"]*(n-1) + cy)/n
            else:
                lines.append({"cy": cy, "items": [it]})

        lines.sort(key=lambda ln: ln["cy"])

        # 2. Xử lý từng dòng vật lý
        physical_lines = []
        for line in lines:
            line["items"].sort(key=lambda it: it.get("x",0))
            
            # Lấy page_w từ OCR truyền sang. Nếu rủi ro bị mất key,
            # tự động lấy điểm kết thúc của chữ nằm xa nhất bên phải làm chiều rộng dự phòng.
            page_w = line["items"][0].get("page_w")
            if not page_w:
                page_w = max(it.get("x", 0) + it.get("w", 0) for it in line["items"])
            
            text_acc = line["items"][0]["text"]
            for i in range(1, len(line["items"])):
                text_acc += " " + line["items"][i]["text"]
            
            text_acc = _clean_garbage(text_acc)
            if not text_acc:
                continue  # Bỏ qua item toàn rác (STRINGER, v.v.) sau khi clean
            
            label = line["items"][0].get("label", "plain text").lower()
            x_start = line["items"][0].get("x", 0)
            block_id = line["items"][0].get("block_id", -1)

            physical_lines.append({
                "text":     text_acc,
                "label":    label,
                "x_start":  x_start,
                "page_w":   page_w,
                "block_id": block_id,
            })

        # 3. Gom đoạn (Heuristic Level 1)
        logical_paragraphs = []
        current_para = None

        for line in physical_lines:
            text = line.get("text", "").strip()
            if not text:
                continue
            
            if current_para is None:
                current_para = {**line, "text": text}
            else:
                prev_text = current_para["text"].strip()
                curr_label = line.get("label", "plain text").lower()
                prev_label = current_para.get("label", "plain text").lower()

                ends_with_punct = prev_text.endswith(('.', ':', '?', '!', ';'))
                starts_lower = text[0].islower()
                
                # Cập nhật Regex để bắt được cả dấu gạch ngang dài (–, —) thay vì chỉ trừ (-)
                is_list_item = bool(re.match(r'^([\-\–\—]|\+|\d+\.\d+|\d+\.)', text))
                is_heading = _is_heading_text(text)

                # Kiểm tra dòng hiện tại có phải list item không
                prev_is_list_item = bool(re.match(r'^([\-\–\—]|\+|\d+\.\d+|\d+\.)', prev_text))

                # Dòng tiếp theo bắt đầu bằng chữ hoa
                starts_upper = text[0].isupper()

                # Cắt đoạn mới nếu:
                # 0. Block_id khác nhau → YOLO detect là 2 vùng riêng → luôn tách (chính xác nhất)
                # 1. Label khác plain text (chuyển sang/đi từ title, table, etc.)
                # 2. Dòng hiện tại là list item hoặc heading
                # 3. Dòng trước kết thúc bằng dấu chấm VÀ dòng này bắt đầu bằng chữ hoa
                # 4. Dòng trước là list item VÀ dòng này bắt đầu bằng chữ hoa (dòng mới của list)
                # 5. Heading tiếp theo (dòng bắt đầu bằng số thứ tự như 1.3.) luôn tách
                curr_block_id = line.get("block_id", -1)
                prev_block_id = current_para.get("block_id", -1)
                if curr_block_id != prev_block_id and curr_block_id != -1 and prev_block_id != -1:
                    flush = True
                elif curr_label != "plain text" or prev_label != "plain text":
                    flush = True
                elif is_list_item or is_heading:
                    flush = True
                elif ends_with_punct and not starts_lower:
                    flush = True
                elif prev_is_list_item and starts_upper and not starts_lower:
                    # Dòng trước là list item kết thúc, dòng này bắt đầu chữ hoa
                    # → rất có thể là 2 list item riêng biệt (dấu - bị OCR bỏ sót)
                    flush = True
                elif starts_upper and not starts_lower and not prev_text[-1].islower():
                    # Dòng trước không kết thúc bằng chữ thường (không phải wrap giữa câu)
                    # VÀ dòng mới bắt đầu bằng chữ hoa → có thể là câu/đoạn mới
                    # Chỉ áp dụng nếu dòng trước đủ dài (không phải fragment ngắn wrap)
                    prev_word_count = len(prev_text.split())
                    if prev_word_count >= 4 and prev_word_count <= 12:
                        flush = True
                    else:
                        flush = False
                elif starts_upper and not starts_lower and len(prev_text.split()) <= 8:
                    # Dòng trước ngắn (<= 8 từ) và dòng mới bắt đầu chữ hoa
                    # → có thể là 2 dòng list item liên tiếp, dấu gạch đầu bị OCR bỏ sót
                    # Không áp dụng nếu dòng trước kết thúc bằng dấu phẩy (tiếp diễn rõ ràng)
                    if not prev_text.endswith(','):
                        flush = True
                    else:
                        flush = False
                else:
                    flush = False

                if flush:
                    logical_paragraphs.append(current_para)
                    current_para = {**line, "text": text}
                else:
                    current_para["text"] += " " + text

        if current_para:
            logical_paragraphs.append(current_para)

        # 4. Xuất Word từ các đoạn văn
        for para in logical_paragraphs:
            p = doc.add_paragraph(para["text"])
            label = para.get("label", "plain text")
            x_start = para.get("x_start", 0)
            page_w = para.get("page_w", 1)

            p.paragraph_format.space_after = Pt(4 if label == "plain text" else 8)

            # Tính tỷ lệ khoảng lùi của lề so với chiều rộng trang
            left_margin_px = 0.04 * page_w
            ratio = (x_start - left_margin_px) / page_w

            if label in ["title", "header"] or _is_heading_text(para["text"]):
                if p.runs: p.runs[0].bold = True
                
                # Chỉ căn giữa nếu nó là HEADING CẤP CAO (CHƯƠNG, MỤC) và nằm sâu vào trong giữa (> 20%)
                # Các mục con (1.1, 1.2, ...) luôn căn trái
                is_main_heading = bool(MAIN_HEADING_RE.match(para["text"].strip()))
                
                if is_main_heading and ratio > 0.2:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    # Có thể thiết lập mức thụt nhẹ nếu nó không nằm sát lề trái
                    if ratio > 0.03:
                        p.paragraph_format.left_indent = Inches(0.2)

            elif label == "table":
                p.insert_paragraph_before("--- [Bảng biểu] ---")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                
                # Xác định xem đoạn này có phải list item không
                clean_text = para["text"].strip()
                is_list_item = bool(re.match(r'^([\-\–\—]|\+|\d+\.\d+|\d+\.)', clean_text))
                
                if is_list_item:
                    # Xử lý các dòng dạng danh sách (-, +, 1.1)
                    if clean_text.startswith("+"):
                        p.paragraph_format.left_indent = Inches(0.5)  # Thụt vô sâu hơn chút
                        p.paragraph_format.first_line_indent = Inches(-0.15) # Treo
                    else:
                        p.paragraph_format.left_indent = Inches(0.25) # Thụt cỡ 2-3 chữ
                        p.paragraph_format.first_line_indent = Inches(-0.15) # Treo
                else:
                    # Đoạn văn bản bình thường: chỉ thụt dòng đầu tiên nếu tọa độ x_start lùi vào trong
                    if ratio > 0.03: 
                        p.paragraph_format.first_line_indent = Inches(0.3) # Cố định thụt dòng đầu (~3 chữ)

        # Ngắt trang nếu chưa phải ảnh cuối cùng
        if res_idx < len(ocr_results) - 1:
            doc.add_page_break()

    file_stream = io.BytesIO()
    doc.save(file_stream)
    file_stream.seek(0)
    return file_stream