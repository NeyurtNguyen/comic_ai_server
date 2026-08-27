import cv2
import numpy as np

def run_inpaint(image_np, boxes_data):
    if not boxes_data:
        return image_np

    mask = np.zeros(image_np.shape[:2], dtype=np.uint8)

    for data in boxes_data:
        # Lấy chính xác mảng 4 điểm của từng dòng chữ con
        raw_points_list = data.get("raw_points", [])
        
        for pt_group in raw_points_list:
            # Ép kiểu về ma trận đa giác của OpenCV
            pts = np.array(pt_group, np.int32)
            pts = pts.reshape((-1, 1, 2))
            
            # Vẽ khối đa giác trắng lấp đầy vùng chữ
            cv2.fillPoly(mask, [pts], 255)

    # THUẬT TOÁN HỦY DIỆT CHỮ: Bơm phồng mask mạnh tay (Kernel 15x15)
    # Lớp phồng này đảm bảo nuốt sạch mọi quầng sáng (halo) và bụi mực quanh chữ
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask_dilated = cv2.dilate(mask, kernel, iterations=1)

    # Dùng INPAINT_TELEA với bán kính lớn (10) để vùng nền trắng tự động hoà quyện
    inpainted_img = cv2.inpaint(image_np, mask_dilated, inpaintRadius=10, flags=cv2.INPAINT_TELEA)
    return inpainted_img