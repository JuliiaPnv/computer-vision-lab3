"""
Склейка панорамных изображений из наборов фотографий.
"""

import cv2 as cv
import numpy as np
import os


def preprocess_image(img):
    """Улучшение контраста изображения с помощью CLAHE."""
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv.merge([l, a, b])
    return cv.cvtColor(lab, cv.COLOR_LAB2BGR)


def create_blend_mask(overlap_region, blend_width=50):
    """Создает маску для плавного блендинга в области перекрытия."""
    h, w = overlap_region.shape[:2]
    mask = np.ones((h, w), dtype=np.float32)
    
    if w > blend_width * 2:
        for i in range(blend_width):
            alpha = i / blend_width
            mask[:, i] = alpha
            mask[:, w - 1 - i] = alpha
    
    if h > blend_width * 2:
        for i in range(blend_width):
            alpha = i / blend_width
            mask[i, :] = np.minimum(mask[i, :], alpha)
            mask[h - 1 - i, :] = np.minimum(mask[h - 1 - i, :], alpha)
    
    return mask


def warp_images(img1, img2, H, use_blending=True):
    """Деформирует второе изображение и склеивает его с первым."""
    rows1, cols1 = img1.shape[:2]
    rows2, cols2 = img2.shape[:2]
    
    list_of_points_1 = np.float32([[0, 0], [0, rows1], [cols1, rows1], [cols1, 0]]).reshape(-1, 1, 2)
    temp_points = np.float32([[0, 0], [0, rows2], [cols2, rows2], [cols2, 0]]).reshape(-1, 1, 2)
    list_of_points_2 = cv.perspectiveTransform(temp_points, H)
    list_of_points = np.concatenate((list_of_points_1, list_of_points_2), axis=0)
    
    [x_min, y_min] = np.int32(list_of_points.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(list_of_points.max(axis=0).ravel() + 0.5)
    translation_dist = [-x_min, -y_min]
    
    H_translation = np.array([[1, 0, translation_dist[0]], 
                              [0, 1, translation_dist[1]], 
                              [0, 0, 1]])
    
    output_img = cv.warpPerspective(img2, H_translation.dot(H), (x_max - x_min, y_max - y_min))
    
    y_start = translation_dist[1]
    y_end = rows1 + translation_dist[1]
    x_start = translation_dist[0]
    x_end = cols1 + translation_dist[0]
    
    if y_start >= 0 and y_end <= output_img.shape[0] and x_start >= 0 and x_end <= output_img.shape[1]:
        roi_output = output_img[y_start:y_end, x_start:x_end]
        mask_img1 = (img1.sum(axis=2) > 0)
        mask_img2 = (roi_output.sum(axis=2) > 0)
        overlap_mask = mask_img1 & mask_img2
        
        if use_blending and np.any(overlap_mask):
            blend_mask = create_blend_mask(roi_output)
            for c in range(3):
                roi_output[:, :, c] = np.where(
                    overlap_mask,
                    (blend_mask * img1[:, :, c] + (1 - blend_mask) * roi_output[:, :, c]).astype(np.uint8),
                    np.where(mask_img2, roi_output[:, :, c], img1[:, :, c])
                )
        else:
            mask = (roi_output.sum(axis=2) == 0)
            for c in range(3):
                roi_output[mask, c] = img1[mask, c]
        
        output_img[y_start:y_end, x_start:x_end] = roi_output
    
    return output_img


def find_homography_and_matches(img1, img2):
    """Находит гомографию между двумя изображениями используя SIFT."""
    detector = cv.SIFT_create(nfeatures=2000)
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    matcher = cv.FlannBasedMatcher(index_params, search_params)
    
    keypoints1, descriptors1 = detector.detectAndCompute(img1, None)
    keypoints2, descriptors2 = detector.detectAndCompute(img2, None)
    
    if descriptors1 is None or descriptors2 is None:
        return None
    
    matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
    
    good = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.7 * n.distance:
                good.append(m)
    
    if len(good) < 10:
        return None
    
    src_pts = np.float32([keypoints1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    
    M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
    
    if M is None:
        return None
    
    return (M, good, keypoints1, keypoints2)


def stitch_two_images(img1, img2):
    """Склеивает два изображения. Пробует оба направления и выбирает лучший вариант."""
    img1_processed = preprocess_image(img1)
    img2_processed = preprocess_image(img2)
    
    result1 = None
    homography_data = find_homography_and_matches(img1_processed, img2_processed)
    if homography_data is not None:
        M, _, _, _ = homography_data
        result1 = warp_images(img1, img2, M, use_blending=True)
    
    result2 = None
    homography_data = find_homography_and_matches(img2_processed, img1_processed)
    if homography_data is not None:
        M, _, _, _ = homography_data
        M_inv = np.linalg.inv(M)
        result2 = warp_images(img2, img1, M_inv, use_blending=True)
    
    if result1 is None and result2 is None:
        return None
    if result1 is None:
        return result2
    if result2 is None:
        return result1
    
    gray1 = cv.cvtColor(result1, cv.COLOR_BGR2GRAY)
    gray2 = cv.cvtColor(result2, cv.COLOR_BGR2GRAY)
    area1 = result1.shape[0] * result1.shape[1]
    area2 = result2.shape[0] * result2.shape[1]
    ratio1 = np.sum(gray1 == 0) / area1 if area1 > 0 else 1.0
    ratio2 = np.sum(gray2 == 0) / area2 if area2 > 0 else 1.0
    
    return result1 if ratio1 < ratio2 else result2


def stitch_panorama(folder_path):
    """Склеивает все изображения из папки в одну панораму."""
    image_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])
    
    if len(image_files) == 0:
        return None
    
    first_image_path = os.path.join(folder_path, image_files[0])
    panorama = cv.imread(first_image_path)
    
    if panorama is None:
        return None
    
    for i in range(1, len(image_files)):
        image_path = os.path.join(folder_path, image_files[i])
        img = cv.imread(image_path)
        
        if img is None:
            continue
        
        result = stitch_two_images(panorama, img)
        
        if result is not None:
            panorama = result
    
    return panorama


def crop_black_edges(img, threshold=5):
    """Обрезает черные и темные края изображения."""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, thresh = cv.threshold(gray, threshold, 255, cv.THRESH_BINARY)
    
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)
    thresh = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)
    
    contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return img
    
    x, y, w, h = cv.boundingRect(contours[0])
    for contour in contours:
        x1, y1, w1, h1 = cv.boundingRect(contour)
        x = min(x, x1)
        y = min(y, y1)
        w = max(w, x1 + w1 - x)
        h = max(h, y1 + h1 - y)
    
    padding = 5
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(img.shape[1] - x, w + 2 * padding)
    h = min(img.shape[0] - y, h + 2 * padding)
    
    return img[y:y+h, x:x+w]


def main():
    """Склеивает панорамы из всех трех папок."""
    base_folder = "task3"
    output_folder = "results"
    os.makedirs(output_folder, exist_ok=True)
    
    for map_folder in ["map1", "map2", "map3"]:
        folder_path = os.path.join(base_folder, map_folder)
        
        if not os.path.exists(folder_path):
            continue
        
        print(f"Обработка папки: {map_folder}...")
        panorama = stitch_panorama(folder_path)
        
        if panorama is not None:
            panorama = crop_black_edges(panorama)
            output_path = os.path.join(output_folder, f"panorama_{map_folder}.jpg")
            cv.imwrite(output_path, panorama)
            print(f"Панорама сохранена: {output_path}")


if __name__ == "__main__":
    main()
