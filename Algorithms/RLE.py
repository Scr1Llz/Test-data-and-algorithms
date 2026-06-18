import os
import time
import pickle
from PIL import Image
import numpy as np

def encode_rle(pixels, width, height):
    answer = [width, height]
    
    if not pixels:
        return answer
    
    counter = 1
    
    for i in range(1, len(pixels)):
        if (pixels[i] != pixels[i-1]):
            answer.append((counter, pixels[i-1]))
            counter = 0
        counter += 1
    
    answer.append((counter, pixels[i-1]))
    
    return answer

def decode_rle(compressed_data):
    width = compressed_data[0]
    height = compressed_data[1]

    decode_pixels = []

    for i in range(2, len(compressed_data)):
        count, value = compressed_data[i]
        decode_pixels.extend([value] * count)
    
    return decode_pixels, width, height

def compress_image_rle(image_path, compressed_path):
    img = Image.open(image_path).convert("RGB")
    pixels = list(img.getdata())
    width, height = img.size

    start_time = time.time()
    compressed_data = encode_rle(pixels, width, height)
    compression_time = time.time() - start_time

    with open(compressed_path, "wb") as f:
        pickle.dump(compressed_data, f)

    return compression_time

def decompress_image_rle(compressed_path, output_image_path):
    with open(compressed_path, "rb") as f:
        compressed_data = pickle.load(f)

    start_time = time.time()
    decoded_pixels, width, height = decode_rle(compressed_data)
    decompression_time = time.time() - start_time

    out_image = Image.new('RGB', (width, height))
    out_image.putdata(decoded_pixels)
    out_image.save(output_image_path)

    return decompression_time
    
if __name__ == "__main__":
    print("Введите название файла: ")
    input_file = input()
    compressed_file = "compressed_rle.bin"
    restored_file = "restored_rle.png"

    print("--- Запуск алгоритма RLE ---")

    t_compress = compress_image_rle(input_file, compressed_file)
    print(f"Сжатие завершено за {t_compress:.2f} сек.")

    t_decompress = decompress_image_rle(compressed_file, restored_file)
    print(f"Восстановление завершено за {t_decompress:.2f} сек.")

    original_file_size = os.path.getsize(input_file)
    compressed_file_size = os.path.getsize(compressed_file)

    print("\nСтатистика:")
    print(f"Размер исходного файла: {original_file_size / 1024:.2f} КБ")
    print(f"Размер сжатого файла: {compressed_file_size / 1024:.2f} КБ")
    print(f"Коэффициент сжатия: {original_file_size / compressed_file_size:.2f}")
