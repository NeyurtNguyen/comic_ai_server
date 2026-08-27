from PIL import ImageDraw, ImageFont

def wrap_text_by_pixels(text, font, max_width):
    words = text.split()
    if not words: return []
    
    lines = []
    current_line = words[0]
    
    for word in words[1:]:
        test_line = current_line + " " + word
        if font.getlength(test_line) <= max_width:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word
            
    lines.append(current_line)
    return lines

def get_optimal_font_size(text, box_width, box_height, font_path, max_font_size=40, min_font_size=8):
    # Lề padding linh hoạt theo kích thước box
    padding_x = max(2, int(box_width * 0.05))
    padding_y = max(2, int(box_height * 0.05))
    safe_width = box_width - 2 * padding_x
    safe_height = box_height - 2 * padding_y
    
    best_size = min_font_size
    best_lines = []
    
    low = min_font_size
    high = max_font_size

    while low <= high:
        mid = (low + high) // 2
        try:
            font = ImageFont.truetype(font_path, mid)
        except:
            font = ImageFont.load_default()

        lines = wrap_text_by_pixels(text, font, safe_width)
        
        ascent, descent = font.getmetrics()
        line_height = ascent + descent
        total_height = len(lines) * line_height * 1.15

        max_line_width = max([font.getlength(l) for l in lines] + [0])

        if total_height <= safe_height and max_line_width <= safe_width:
            best_size = mid
            best_lines = lines
            low = mid + 1 
        else:
            high = mid - 1 
            
    # Ép buộc cắt dòng lần cuối dù có chạm đáy min_font_size
    try:
        final_font = ImageFont.truetype(font_path, best_size)
    except:
        final_font = ImageFont.load_default()
        
    final_lines = wrap_text_by_pixels(text, final_font, safe_width)
    return final_font, final_lines

def run_typeset(pil_image, boxes_data, translated_texts):
    draw = ImageDraw.Draw(pil_image)
    font_path = "fonts/KOMIKAX_.ttf" 

    for idx, data in enumerate(boxes_data):
        if idx >= len(translated_texts): break
            
        x_min, y_min, x_max, y_max = data["box"]
        text = translated_texts[idx]
        box_width, box_height = x_max - x_min, y_max - y_min
        
        if box_width < 15 or box_height < 15: continue
            
        font, wrapped_lines = get_optimal_font_size(text, box_width, box_height, font_path)
        
        ascent, descent = font.getmetrics()
        line_height = ascent + descent
        total_text_height = len(wrapped_lines) * line_height * 1.15
        
        # Bắt đầu tính toạ độ để dán toàn bộ block text vào chính giữa
        current_y = y_min + (box_height - total_text_height) / 2
        center_x = x_min + box_width / 2
        
        # Độ dày của viền trắng ăn theo size chữ
        stroke_width = max(1, font.size // 15)
        
        for line in wrapped_lines:
            # Dùng anchor="mm" để căn giữa hoàn hảo theo cả toạ độ X và Y
            draw.text(
                (center_x, current_y + line_height / 2), 
                line, 
                fill=(0, 0, 0), 
                font=font, 
                anchor="mm", 
                stroke_width=stroke_width, 
                stroke_fill=(255, 255, 255) # Viền trắng bảo vệ nét chữ
            )
            current_y += line_height * 1.15

    return pil_image
