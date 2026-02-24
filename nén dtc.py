import cv2
import numpy as np

def dct2(a):
    return cv2.dct(np.float32(a))  # Apply 2D DCT

def idct2(a):
    return cv2.idct(np.float32(a))  # Apply 2D IDCT

def compress_image_dct(image_path, quantization_step=10, save_reconstructed=True):
    """
    Compresses an image using DCT and quantization.

    Args:
        image_path (str): Path to the image file.
        quantization_step (int, optional): Quantization step size. Defaults to 10.
        save_reconstructed (bool, optional): Whether to save the reconstructed image. Defaults to True.

    Returns:
        tuple: A tuple containing the original image size, compressed DCT coefficients size,
               and optionally the reconstructed image size.
    """

    img = cv2.imread(image_path)

    img_dct = dct2(img)

    # Quantization for compression (replace with your strategy if needed)
    img_dct_quantized = np.round(img_dct / quantization_step) * quantization_step

    img_size_before = img.shape[0] * img.shape[1] * img.shape[2]  # Assuming BGR color

    # Calculate compressed size (size of DCT coefficients)
    img_size_after = img_dct_quantized.size * img_dct_quantized.dtype.itemsize

    if save_reconstructed:
        img_reconstructed = idct2(img_dct_quantized)
        img_reconstructed_size = img_reconstructed.shape[0] * img_reconstructed.shape[1] * img_reconstructed.shape[2]

        # Save reconstructed image (optional)
        cv2.imwrite('compressed_image.jpg', img_reconstructed)

        print("Original image size:", img_size_before, "bytes")
        print("Compressed image size:", img_size_after, "bytes (DCT coefficients)")
        print("Reconstructed image size:", img_reconstructed_size, "bytes")
    else:
        print("Original image size:", img_size_before, "bytes")
        print("Compressed image size:", img_size_after, "bytes (DCT coefficients)")

    return img_size_before, img_size_after, img_reconstructed_size if save_reconstructed else None

# Example usage
image_path = 'dogANDgrass.jpg'
img = cv2.imread(image_path).astype(np.float32)  # Convert to float32
img_dct = cv2.dct(img)
# original_size, compressed_size, reconstructed_size = compress_image_dct(image_path)
#
# print("Compression ratio:", original_size / compressed_size)

# Optional: If save_reconstructed is True, you can access the reconstructed image
# using img_reconstructed (assuming save_reconstructed was set to True in the function call)