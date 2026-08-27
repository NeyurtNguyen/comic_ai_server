from paddleocr import PaddleOCR
import numpy as np
import cv2
import logging

logging.getLogger("ppocr").setLevel(logging.ERROR)

ocr_engine = PaddleOCR(use_angle_cls=True, lang='en')

def get_smart_slices(image_np, max_height=1500):
    """
    Thuật toán cắt lát ảnh dài (Webtoon) thông minh.
    Tìm các dòng trống (ít chi tiết nét vẽ nhất) để cắt, tránh làm đứt chữ.
    """
    h, w = image_np.shape[:2]
    if h <= max_height:
        return [(0, h)]
        
    # Chuyển xám và dò đường viền (Canny edge detection)
    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    # Tính tổng lượng nét vẽ trên từng dòng pixel ngang
    row_sums = np.sum(edges, axis=1)
    
    slices = []
    start_y = 0
    while start_y < h:
        end_y = start_y + max_height
        if end_y >= h:
            slices.append((start_y, h))
            break
            
        # Vùng tìm kiếm: Quét ngược lên 400 pixel từ mốc max_height
        # Để tìm ra dòng tĩnh lặng nhất (ít nét vẽ nhất) làm điểm cắt an toàn
        search_start = max(start_y + 100, end_y - 400)
        search_end = end_y
        
        window = row_sums[search_start:search_end]
        cut_y = search_start + np.argmin(window) # Vị trí trắng/trống nhất
        
        slices.append((start_y, cut_y))
        start_y = cut_y
        
    return slices

def merge_boxes(boxes_data, img_shape):
    if not boxes_data: return []
    
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    for data in boxes_data:
        pts = np.array(data["points"], np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
        
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mask_dilated = cv2.dilate(mask, kernel, iterations=1)
    
    contours, _ = cv2.findContours(mask_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    merged_blocks = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        group_boxes = []
        
        for data in boxes_data:
            pts = np.array(data["points"])
            cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])
            if x <= cx <= x + w and y <= cy <= y + h:
                group_boxes.append(data)
                
        if group_boxes:
            group_boxes.sort(key=lambda b: (min(p[1] for p in b["points"]), min(p[0] for p in b["points"])))
            
            real_x_min = int(min(min(p[0] for p in b["points"]) for b in group_boxes))
            real_y_min = int(min(min(p[1] for p in b["points"]) for b in group_boxes))
            real_x_max = int(max(max(p[0] for p in b["points"]) for b in group_boxes))
            real_y_max = int(max(max(p[1] for p in b["points"]) for b in group_boxes))
            
            full_text = " ".join([b["text"] for b in group_boxes])
            
            merged_blocks.append({
                "box": (real_x_min, real_y_min, real_x_max, real_y_max),
                "text": full_text,
                "raw_points": [b["points"] for b in group_boxes] 
            })
            
    return merged_blocks

def run_ocr(image_np):
    # Sử dụng Smart Slicing thay vì đọc nguyên ảnh
    slices = get_smart_slices(image_np, max_height=1500)
    all_boxes_data = []

    for (start_y, end_y) in slices:
        # Cắt riêng khúc ảnh để AI xử lý
        chunk = image_np[start_y:end_y, :]
        results = ocr_engine.ocr(chunk, cls=True)
        
        if not results or not results[0]: 
            continue

        for line in results[0]:
            box = line[0] 
            text = line[1][0].strip()
            confidence = line[1][1]
            
            if not text or confidence < 0.5: continue

            # Dịch chuyển lại tọa độ Y của các góc bù lại cho phần ảnh bị cắt
            offset_box = [[p[0], p[1] + start_y] for p in box]

            all_boxes_data.append({
                "points": offset_box,
                "text": text
            })
            
    # Hợp nhất tất cả các khúc lại thành tọa độ trên bức ảnh 6424px gốc
    return merge_boxes(all_boxes_data, image_np.shape)