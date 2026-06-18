import os
import time
import heapq
import pickle
from collections import Counter
import numpy as np
from PIL import Image

class HuffmanNode:
    _node_counter = 0

    def __init__(self, value=None, freq=0, left=None, right=None):
        self.value = value
        self.freq = freq
        self.left = left
        self.right = right

        self._id = HuffmanNode._node_counter
        HuffmanNode._node_counter += 1

    def __lt__(self, other):
        if self.freq == other.freq:
            return self._id < other._id
        return self.freq < other.freq

def build_huffman_tree(data):
    frequencies = Counter(data)
    heap = []
    
    for value, freq in frequencies.items():
         heapq.heappush(heap, HuffmanNode(value=value, freq=freq))
         
    if len(heap) == 1:
         single_node = heapq.heappop(heap)
         dummy_node = HuffmanNode(value=None, freq=0)
         return HuffmanNode(freq=single_node.freq, left=single_node, right=dummy_node)
        
    while len(heap) > 1:
        left_child = heapq.heappop(heap)
        right_child = heapq.heappop(heap)

        merged_freq = left_child.freq + right_child.freq
        merged_node = HuffmanNode(value=None, freq=merged_freq, left=left_child, right=right_child)
        heapq.heappush(heap, merged_node)

    return heapq.heappop(heap)

def generate_codebook(node, current_code="", codebook=None):
    if codebook is None:
        codebook = {}

    if node.value is not None:
        codebook[node.value] = current_code
        return codebook

    if node.left:
        generate_codebook(node.left, current_code + "0", codebook)
    if node.right and node.right.freq > 0:
        generate_codebook(node.right, current_code + "1", codebook)

    return codebook

def encode_huffman(data_array, codebook):
    BITS_IN_BYTE = 8
    bit_string = "".join(codebook[pixel] for pixel in data_array)
    padding = (BITS_IN_BYTE - len(bit_string) % BITS_IN_BYTE) % BITS_IN_BYTE
    bit_string += "0" * padding

    byte_array = bytearray()
    for i in range (0, len(bit_string), BITS_IN_BYTE):
        byte = bit_string[i:i+BITS_IN_BYTE]
        byte_array.append(int(byte, 2))

    return bytes(byte_array), padding

def decode_huffman(encode_bytes, padding, root, total_pixels):
    bit_string = "".join(f"{byte:08b}" for byte in encode_bytes)

    if padding > 0:
        bit_string = bit_string[:-padding]

    decoded_pixels= []
    current_node = root

    if root.left and root.left.value is not None and root.right.freq == 0:
        return [root.left.value] * total_pixels

    for bit in bit_string:
        if bit == '0':
            current_node = current_node.left
        else:
            current_node = current_node.right

        if current_node.value is not None:
            decoded_pixels.append(current_node.value)
            current_node = root

    return decoded_pixels

def compress_image_huffman(input_path, output_path):
    start_time = time.time()

    img = Image.open(input_path).convert("RGB")
    img_array = np.array(img)
    original_shape = img_array.shape

    flat_data = img_array.flatten().tolist()

    huffman_tree = build_huffman_tree(flat_data)
    codebook = generate_codebook(huffman_tree)
    encoded_bytes, padding = encode_huffman(flat_data, codebook)
    compress_time = time.time() - start_time

    with open(output_path, 'wb') as f:
        metadata = {
            'shape': original_shape,
            'padding': padding,
            'tree': huffman_tree,
            'length': len(flat_data)
        }
        pickle.dump(metadata, f)
        f.write(encoded_bytes)

    return compress_time

def decompress_image_huffman(compressed_path, output_path):
    start_time = time.time()

    with open(compressed_path, 'rb') as f:
        metadata = pickle.load(f)
        encoded_bytes = f.read()

    decoded_flat_data = decode_huffman(
        encoded_bytes,
        metadata['padding'],
        metadata['tree'],
        metadata['length']
    )

    restored_array = np.array(decoded_flat_data, dtype=np.uint8).reshape(metadata['shape'])
    Image.fromarray(restored_array).save(output_path)
    decompress_time = time.time() - start_time
    return decompress_time

if __name__ == "__main__":
    print("Введите название изображения")
    input_file = input()
    compressed_file = "compressed_huffman.bin"
    restored_file = "restored_huffman.png"

    print("--- Запуск алгоритма Хаффмана ---")

    t_compress = compress_image_huffman(input_file, compressed_file)
    print(f"Сжатие: {t_compress:.2f} сек.")

    t_decompress = decompress_image_huffman(compressed_file, restored_file)
    print(f"Восстановление: {t_decompress:.2f} сек.")

    orig_size = os.path.getsize(input_file)
    comp_size = os.path.getsize(compressed_file)

    print("\nСтатистика:")
    print(f"Размер исходного: {orig_size / 1024:.2f} КБ")
    print(f"Размер сжатого: {comp_size / 1024:.2f} КБ")
    print(f"Коэффициент сжатия: {orig_size / comp_size:.2f}")
