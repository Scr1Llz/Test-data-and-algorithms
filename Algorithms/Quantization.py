import os
import time
import pickle
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

def compress_image_quantization(image_path, compressed_path, num_colors=16):
    img = Image.open(image_path).convert('RGB')
    width, height = img.size

    pixels = np.array(img).reshape(-1, 3)

    start_time = time.time()
    boxes = [pixels]

    while len(boxes) < num_colors:
        new_boxes = []
        for box in boxes:
            if len(box) == 0:
                continue

            r_range = np.max(box[:, 0]) - np.min(box[:, 0])
            g_range = np.max(box[:, 1]) - np.min(box[:, 1])
            b_range = np.max(box[:, 2]) - np.min(box[:, 2])

            sort_channel = 0
            if g_range >= r_range and g_range >= b_range:
                sort_channel = 1
            elif b_range >= r_range and b_range >= g_range:
                sort_channel = 2

            box = box[box[:, sort_channel].argsort()]

            median_index = len(box) // 2
            box1 = box[:median_index]
            box2 = box[:median_index]

            new_boxes.append(box1)
            new_boxes.append(box2)

        boxes = new_boxes

    palette = []

    indixes = np.zeros(len(pixels), dtype=np.uint8)
    
    original_pixels_with_ids = np.hstack((np.array(img).reshape(-1, 3), np.arange(len(pixels)).reshape(-1, 1)))

    tracking_boxes = [original_pixels_with_ids]
    while len(tracking_boxes) < num_colors:
        new_tracking = []
        for t_box in tracking_boxes:
            if len(t_box) == 0:
                continue
            r_range = np.max(t_box[:, 0]) - np.min(t_box[:, 0])
            g_range = np.max(t_box[:, 1]) - np.min(t_box[:, 1])
            b_range = np.max(t_box[:, 2]) - np.min(t_box[:, 2])
            
            sort_channel = 0
            if g_range >= r_range and g_range >= b_range:
                sort_channel = 1
            elif b_range >= r_range and b_range >= g_range:
                sort_channel = 2
                
            t_box = t_box[t_box[:, sort_channel].argsort()]
            median_index = len(t_box) // 2
            new_tracking.append(t_box[:median_index])
            new_tracking.append(t_box[median_index:])
        tracking_boxes = new_tracking

    for color_idx, t_box in enumerate(tracking_boxes):
        if len(t_box) == 0:
            palette.extend([0, 0, 0])
            continue

        mean_color = np.mean(t_box[:, :3], axis=0).astype(np.uint8)
        palette.extend(mean_color.tolist())
        
        pixel_indixes = t_box[:, 3].astype(int)
        indixes[pixel_indixes] = color_idx

    indixes_matrix = indixes.reshape((height, width))
    
    compression_time = time.time() - start_time

    compressed_data = ((width, height), num_colors, palette, indixes_matrix)
    with open(compressed_path, "wb") as f:
        pickle.dump(compressed_data, f)
        
    return compression_time, img

def decompress_image_quantization(compressed_path, output_image_path):
    with open(compressed_path, "rb") as f:
        size, num_colors, palette, indixes = pickle.load(f)

    start_time = time.time()
    
    palette_array = np.array(palette, dtype=np.uint8).reshape((num_colors, 3))
    
    restored_pixels = palette_array[indixes]
    
    restored_img = Image.fromarray(restored_pixels, 'RGB')
    decompression_time = time.time() - start_time

    restored_img.save(output_image_path)
    return decompression_time, restored_img

if __name__ == "__main__":
    print("Введите название файла: ")
    input_file = input()
    compressed_file = "compressed_quant.bin"
    restored_file = "restored_quant.png"
    
    num_colors = 256

    print(f"--- Запуск алгоритма Квантования цветов (Палитра: {num_colors} цветов) ---")

    t_compress, original_img = compress_image_quantization(input_file, compressed_file, num_colors)
    print(f"Сжатие завершено за {t_compress:.2f} сек.")

    t_decompress, restored_img = decompress_image_quantization(compressed_file, restored_file)
    print(f"Восстановление завершено за {t_decompress:.2f} сек.")

    orig_array = np.array(original_img)
    restored_array = np.array(restored_img)
    
    psnr_val = compute_psnr(orig_array, restored_array)
    ssim_val = compute_ssim(orig_array, restored_array, channel_axis=2)

    original_file_size = os.path.getsize(input_file)
    compressed_file_size = os.path.getsize(compressed_file)

    print("\nСтатистика:")
    print(f"Размер исходного файла: {original_file_size / 1024:.2f} КБ")
    print(f"Размер сжатого файла: {compressed_file_size / 1024:.2f} КБ")
    print(f"Коэффициент сжатия: {original_file_size / compressed_file_size:.2f}")
    print(f"PSNR (Пиковое отношение сигнал/шум): {psnr_val:.2f} дБ")
    print(f"SSIM (Индекс структурного сходства): {ssim_val:.4f}")

