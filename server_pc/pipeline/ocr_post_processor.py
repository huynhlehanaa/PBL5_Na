import re
from symspellpy import SymSpell, Verbosity
from underthesea import text_normalize

class OcrPostProcessor:
    # Tải công cụ kiểm tra chính tả SymSpell với từ điển tiếng Việt và khoảng cách chỉnh sửa tối đa là 2
    def __init__(self, dictionary_path="vietnamese_dictionary.txt", max_edit_distance=2):
        self.sym_spell = SymSpell(max_dictionary_edit_distance=max_edit_distance, prefix_length=7)
        self.sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1, encoding="utf-8")

    def correct_spelling(self, raw_text):
        words = raw_text.split()
        corrected_words = []
        for word in words:
            if len(word) == 1:
                corrected_words.append(word)
                continue
            if any(char.isdigit() for char in word):
                corrected_words.append(word)
                continue
            if not word.isalpha():
                corrected_words.append(word)
                continue
            if word.isupper():
                corrected_words.append(word)
                continue

            is_title = word.istitle()
            suggestions = self.sym_spell.lookup(word, Verbosity.CLOSEST, max_edit_distance=2, include_unknown=True)
            if suggestions:
                term = suggestions[0].term
                if is_title:
                    term = term.capitalize()
                else:
                    term = term.lower()
                corrected_words.append(term)
            else:
                corrected_words.append(word)
        return " ".join(corrected_words)

    def remove_infinite_loops(self, text):
        """Loại bỏ các từ lặp lại vô hạn: sử dụng regex để phát hiện và loại bỏ các chuỗi từ lặp lại liên tiếp nhau hơn 2 lần,
        tránh trường hợp model bị mắc kẹt trong vòng lặp tạo ra cùng một từ hoặc cụm từ nhiều lần."""
        return re.sub(r'(\b\w+\b)( \1){2,}', r'\1', text, flags=re.IGNORECASE)

    def normalize_structure(self, text):
        text = re.sub(r'(?i)^(c[a-zâàáảãạ]+|q[a-z]+)\s*(\d+)[:.]*', r'Câu \2: ', text)
        text = re.sub(r'^\s*([A-D])\s*[\)\.]\s*', r'\1. ', text)
        text = re.sub(r'\b([A-D])\s*[\)\.]', r'\1.', text)
        text = re.sub(r'\(\s+([^\)]+?)\s+\)', r'(\1)', text)
        text = re.sub(r'\s*-\s*', '-', text)
        return text

    def filter_tail_hallucinations(self, text, confidence_scores=None, threshold=0.5):
        """Kiểm tra từ cuối cùng của chuỗi, nếu độ tự tin của từ đó thấp hơn ngưỡng và từ đó không có trong từ điển SymSpell,
        thì loại bỏ từ đó khỏi kết quả cuối cùng để tránh hallucination rác ở đuôi."""
        if not confidence_scores or len(confidence_scores) == 0:
            return text
        
        words = text.split()
        if len(words) == 0:
            return text
            
        last_word = words[-1]
        
        if len(confidence_scores) == len(words):
            last_score = confidence_scores[-1]
            if last_score < threshold:
                suggestions = self.sym_spell.lookup(last_word, Verbosity.TOP, max_edit_distance=0)
                if not suggestions:
                    return " ".join(words[:-1])
        return text

    # Hàm chính để xử lý text sau OCR, bao gồm các bước: lọc rác ở đuổi, xóa từ lặp, chuẩn hóa cấu trúc câu, sửa chính tả và chuẩn hóa tiếng Việt.
    def process_text(self, raw_text, confidence_score=None, threshold=0.5):
        filtered_text = self.filter_tail_hallucinations(raw_text, confidence_score, threshold)
        deduplicated_text = self.remove_infinite_loops(filtered_text)
        structured_text = self.normalize_structure(deduplicated_text)
        spell_checked_text = self.correct_spelling(structured_text)
        final_output = text_normalize(spell_checked_text)
        return final_output
