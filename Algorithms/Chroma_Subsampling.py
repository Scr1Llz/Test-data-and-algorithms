import os
import time
import pickle
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

def rgb_to_ycbcr(rgb_array):
    R = rgb_array[:, :, 0]
    G = rgb_array[:, :, 1]
    B = rgb_array[:, :, 2]

    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.1687 * R - 0.3313 * G + 0.5 * B + 128
    Cr = 0.5 * R - 0.4187 * G - 0.0813 * B + 128

    return Y, Cb, Cr


def ycbcr_to_rgb(Y, Cb, Cr):
    R = Y + 1.402 * (Cr - 128)
    G = Y - 0.34414 * (Cb - 128) - 0.71414 * (Cr - 128)
    B = Y + 1.772 * (Cb - 128)

    R = np.clip(R, 0, 255)
    G = np.clip(G, 0, 255)
    B = np.clip(B, 0, 255)

    return np.stack((R, G, B), axis=2).astype(np.uint8)

def compress_image_subsampling(image_path, compressed_path):
    img = Image.open(image_path).convert('RGB')

    width, height = img.size
    if width % 2 != 0: width -= 1
    if height % 2 != 0: height -= 1
    img = img.crop((0, 0, width, height))

    rgb_array = np.array(img, dtype=float)

    start_time = time.time()

    Y, Cb, Cr = rgb_to_ycbcr(rgb_array)

    Cb_sub = Cb.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))
    Cr_sub = Cr.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))

    Y_encoded = Y.astype(np.uint8)
    Cb_encoded = Cb_sub.astype(np.uint8)
    Cr_encoded = Cr_sub.astype(np.uint8)

    compression_time = time.time() - start_time

    compressed_data = ((width, height), Y_encoded, Cb_encoded, Cr_encoded)
    with open(compressed_path, "wb") as f:
        pickle.dump(compressed_data, f)

    return compression_time, img

def decompress_image_subsampling(compressed_path, output_image_path):
    with open(compressed_path, "rb") as f:
        (width, height), Y_encoded, Cb_encoded, Cr_encoded = pickle.load(f)

    start_time = time.time()

    Y = Y_encoded.astype(float)

    Cb_restored = np.repeat(np.repeat(Cb_encoded.astype(float), 2, axis=0), 2, axis=1)
    Cr_restored = np.repeat(np.repeat(Cr_encoded.astype(float), 2, axis=0), 2, axis=1)

    rgb_restored = ycbcr_to_rgb(Y, Cb_restored, Cr_restored)

    decompression_time = time.time() - start_time

    restored_img = Image.fromarray(rgb_restored, 'RGB')
    restored_img.save(output_image_path)

    return decompression_time, restored_img

if __name__ == "__main__":
    print("Введите название файла: ")
    input_file = input()
    compressed_file = "compressed_subsample.bin"
    restored_file = "restored_subsample.png"

    print(f"--- Запуск алгоритма Цветовой субдискретизации (4:2:0) ---")

    t_compress, original_img = compress_image_subsampling(input_file, compressed_file)
    print(f"Сжатие завершено за {t_compress:.2f} сек.")

    t_decompress, restored_img = decompress_image_subsampling(compressed_file, restored_file)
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