import cv2
import numpy as np

# Load the RGB image
img2 = cv2.imread('dogANDgrass.jpg', cv2.IMREAD_COLOR)
cv2.imshow('Image', img2)

def compress_image(img, quality):
    # Split the image into RGB channels
    b, g, r = cv2.split(img)
    # Apply 2D Discrete Cosine Transform (DCT) to each channel
    dct_b = cv2.dct(np.float32(b))
    dct_g = cv2.dct(np.float32(g))
    dct_r = cv2.dct(np.float32(r))
    # Set the quality (0-100)
    quality = quality / 100.0
    # Quantization Matrix (JPEG standard)
    quantization = np.array([[16, 11, 10, 16, 24, 40, 51, 61],
                             [12, 12, 14, 19, 26, 58, 60, 55],
                             [14, 13, 16, 24, 40, 57, 69, 56],
                             [14, 17, 22, 29, 51, 87, 80, 62],
                             [18, 22, 37, 56, 68, 109, 103, 77],
                             [24, 35, 55, 64, 81, 104, 113, 92],
                             [49, 64, 78, 87, 103, 121, 120, 101],
                             [72, 92, 95, 98, 112, 100, 103, 99]])

    # Expand quantization matrix to match the shape of DCT coefficients
    rows, cols = b.shape
    quantization = np.tile(quantization, (rows // 8 + 1, cols // 8 + 1))
    quantization = quantization[:rows, :cols]
    # Apply quantization to the DCT coefficients of each channel
    dct_quantized_b = np.round(dct_b / (quantization * quality))
    dct_quantized_g = np.round(dct_g / (quantization * quality))
    dct_quantized_r = np.round(dct_r / (quantization * quality))
    # Reverse quantization
    dct_dequantized_b = dct_quantized_b * (quantization * quality)
    dct_dequantized_g = dct_quantized_g * (quantization * quality)
    dct_dequantized_r = dct_quantized_r * (quantization * quality)
    # Apply inverse DCT to each channel
    compressed_b = cv2.idct(dct_dequantized_b)
    compressed_g = cv2.idct(dct_dequantized_g)
    compressed_r = cv2.idct(dct_dequantized_r)
    # Ensure values are between 0 and 255
    compressed_b[compressed_b < 0] = 0
    compressed_g[compressed_g < 0] = 0
    compressed_r[compressed_r < 0] = 0
    compressed_b[compressed_b > 255] = 255
    compressed_g[compressed_g > 255] = 255
    compressed_r[compressed_r > 255] = 255
    # Convert to uint8 (necessary for saving image)
    compressed_b = np.uint8(compressed_b)
    compressed_g = np.uint8(compressed_g)
    compressed_r = np.uint8(compressed_r)
    # Merge the compressed channels back into an RGB image
    rgb_compressed_img = cv2.merge((compressed_b, compressed_g, compressed_r))

    return rgb_compressed_img

# # Compress the image with quality factor of 10 (adjust as needed)
rgb_compressed_img = compress_image(img2, 6)
#
# # Save the compressed image
cv2.imwrite('rgb_compressed_image.jpg', rgb_compressed_img)
# # Lấy dung lượng của file ảnh
#
#
# # Display the compressed image (optional)
cv2.imshow('rgb_Compressed Image', rgb_compressed_img)
cv2.waitKey(0)