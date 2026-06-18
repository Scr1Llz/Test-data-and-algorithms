import pickle
import time
import os
from PIL import Image
import numpy as np

def lzw_compress(uncompressed_bytes):
    dict_size = 256
    dictionary = {bytes([i]): i for i in range(dict_size)}
    current_sequence = b""
    compressed_codes = []
    for next_byte in uncompressed_bytes:
        combined_sequence = current_sequence + bytes([next_byte])
        if combined_sequence in dictionary:
            current_sequence = combined_sequence
        else:
            compressed_codes.append(dictionary[current_sequence])
            dictionary[combined_sequence] = dict_size
            dict_size += 1
            current_sequence = bytes([next_byte])
    if current_sequence:
        compressed_codes.append(dictionary[current_sequence])
    return compressed_codes

def lzw_decompress(compressed_codes):
    dict_size = 256
    dictionary = {i: bytes([i]) for i in range(dict_size)}
    decompressed_bytes = bytearray()
    if not compressed_codes:
        return decompressed_bytes
    current_sequence = bytes([compressed_codes.pop(0)])
    decompressed_bytes += current_sequence
    for code in compressed_codes:
        if code in dictionary:
            entry = dictionary[code]
        elif code == dict_size:
            entry = current_sequence + bytes([current_sequence[0]])
        else:
            raise ValueError("Ошибка декомпрессии: обнаружен некорректный код.")
        decompressed_bytes += entry
        dictionary[dict_size] = current_sequence + bytes([entry[0]])
        dict_size += 1
        current_sequence = entry
    return decompressed_bytes

def compress_image_lzw(image_path, compressed_path):
    img = Image.open(image_path).convert("RGB")
    width, height = img.size
    r_channel, g_channel, b_channel = img.split()
    r_bytes = np.array(r_channel).flatten().tobytes()
    g_bytes = np.array(g_channel).flatten().tobytes()
    b_bytes = np.array(b_channel).flatten().tobytes()

    start_time = time.time()
    r_compressed = lzw_compress(r_bytes)
    g_compressed = lzw_compress(g_bytes)
    b_compressed = lzw_compress(b_bytes)
    compression_time = time.time() - start_time

    with open(compressed_path, "wb") as f:
        pickle.dump(((r_compressed, g_compressed, b_compressed), img.size), f)
    return compression_time

def decompress_image_lzw(compressed_path, output_image_path):
    start_time = time.time()
    with open(compressed_path, "rb") as f:
        (r_codes, g_codes, b_codes), image_size = pickle.load(f)
        
    r_bytes = lzw_decompress(r_codes)
    g_bytes = lzw_decompress(g_codes)
    b_bytes = lzw_decompress(b_codes)
    decompression_time = time.time() - start_time

    width, height = image_size

    r_array = np.frombuffer(r_bytes, dtype=np.uint8).reshape((height, width))
    g_array = np.frombuffer(g_bytes, dtype=np.uint8).reshape((height, width))
    b_array = np.frombuffer(b_bytes, dtype=np.uint8).reshape((height, width))

    restored_img = Image.merge(
        "RGB",
        (
            Image.fromarray(r_array),
            Image.fromarray(g_array),
            Image.fromarray(b_array),
        ),
    )
    restored_img.save(output_image_path)
    return decompression_time

if __name__ == "__main__":
    print("Введите название файла: ")
    input_file = input()
    compressed_file = "compressed_lzw.bin"
    restored_file = "restored_lzw.png"

    print("--- Запуск алгоритма LZW ---")

    t_compress = compress_image_lzw(input_file, compressed_file)
    print(f"Сжатие завершено за {t_compress:.2f} сек.")

    t_decompress = decompress_image_lzw(compressed_file, restored_file)
    print(f"Восстановление завершено за {t_decompress:.2f} сек.")

    original_file_size = os.path.getsize(input_file)
    compressed_file_size = os.path.getsize(compressed_file)

    print("\nСтатистика:")
    print(f"Размер исходного файла: {original_file_size / 1024:.2f} КБ")
    print(f"Размер сжатого файла: {compressed_file_size / 1024:.2f} КБ")
    print(f"Коэффициент сжатия: {original_file_size / compressed_file_size:.2f}")
    
    

