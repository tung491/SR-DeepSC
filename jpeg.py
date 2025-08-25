import json

import numpy as np
import wandb
from scipy.fftpack import dct, idct
import cv2


def rgb_to_ycbcr(image):
    # Conversion matrix from ITU-R BT.601 version (SDTV)
    xform = np.array([[0.299, 0.587, 0.114],
                      [-0.168736, -0.331264, 0.5],
                      [0.5, -0.418688, -0.081312]])
    ycbcr = image.dot(xform.T)
    ycbcr[:, :, [1, 2]] += 128.0
    return ycbcr


def ycbcr_to_rgb(image):
    # Inverse conversion
    xform = np.array([[1.0, 0.0, 1.402],
                      [1.0, -0.344136, -0.714136],
                      [1.0, 1.772, 0.0]])
    rgb = image.astype(np.float32)
    rgb[:, :, [1, 2]] -= 128.0
    rgb = rgb.dot(xform.T)
    rgb = np.clip(rgb, 0, 255)
    return rgb.astype(np.uint8)


def chroma_subsample(c_channel):
    # Subsample the chrominance channel by a factor of 2 in both dimensions (4:2:0)
    return c_channel[::2, ::2]


def chroma_upsample(c_channel, height, width):
    # Upsample the chrominance channel to the original size
    c_up = np.repeat(np.repeat(c_channel, 2, axis=0), 2, axis=1)
    return c_up[:height, :width]


def pad_image(image, block_size):
    # Pad the image to make its dimensions a multiple of block_size
    h, w = image.shape[:2]
    pad_h = (block_size - (h % block_size)) % block_size
    pad_w = (block_size - (w % block_size)) % block_size
    padded_image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    return padded_image, h, w


def jpeg_encode_channel(channel, quant_matrix):
    # Shift pixel values by -128
    img = channel - 128
    height, width = img.shape

    # Process the image in 8x8 blocks
    encoded_blocks = []
    for i in range(0, height, 8):
        for j in range(0, width, 8):
            # Extract 8x8 block
            block = img[i:i + 8, j:j + 8]
            # If block is smaller than 8x8, pad it
            if block.shape[0] != 8 or block.shape[1] != 8:
                block = np.pad(block, ((0, 8 - block.shape[0]), (0, 8 - block.shape[1])), mode='constant')
            # Apply 2D DCT to the block
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            # Quantize the DCT coefficients
            quant_block = np.round(dct_block / quant_matrix)
            # Flatten the block and append to the list
            encoded_blocks.append(quant_block.flatten())

    return encoded_blocks, height, width


def jpeg_decode_channel(encoded_blocks, quant_matrix, height, width):
    # Initialize the reconstructed image
    img_recon = np.zeros((height, width), dtype=np.float32)

    block_index = 0
    # Process the encoded blocks to reconstruct the image
    for i in range(0, height, 8):
        for j in range(0, width, 8):
            # Get the quantized block
            quant_block = encoded_blocks[block_index].reshape(8, 8)
            block_index += 1
            # Dequantize the DCT coefficients
            dequant_block = quant_block * quant_matrix
            # Apply inverse 2D DCT to the block
            idct_block = idct(idct(dequant_block.T, norm='ortho').T, norm='ortho')
            # Trim the block if it goes beyond the image boundaries
            h_end = min(i + 8, height)
            w_end = min(j + 8, width)
            idct_block = idct_block[:h_end - i, :w_end - j]
            # Place the block into the reconstructed image
            img_recon[i:h_end, j:w_end] = idct_block

    # Add 128 to shift back to uint8 range
    img_recon = img_recon + 128
    return img_recon


def jpeg_encode(image, q_y, q_c):
    # Convert RGB to YCbCr
    ycbcr = rgb_to_ycbcr(image).astype(np.float32)
    height, width, _ = ycbcr.shape

    # Pad Y channel to multiple of 8
    Y_padded, h_Y, w_Y = pad_image(ycbcr[:, :, 0], 8)
    # Pad Cb and Cr channels to multiple of 8 after subsampling
    Cb_subsampled = chroma_subsample(ycbcr[:, :, 1])
    Cr_subsampled = chroma_subsample(ycbcr[:, :, 2])
    Cb_padded, h_Cb, w_Cb = pad_image(Cb_subsampled, 8)
    Cr_padded, _, _ = pad_image(Cr_subsampled, 8)

    # Encode each channel
    encoded_Y, _, _ = jpeg_encode_channel(Y_padded, q_y)
    encoded_Cb, _, _ = jpeg_encode_channel(Cb_padded, q_c)
    encoded_Cr, _, _ = jpeg_encode_channel(Cr_padded, q_c)

    return {
        'Y': encoded_Y,
        'Cb': encoded_Cb,
        'Cr': encoded_Cr,
        'size': (height, width),
        'size_Y': Y_padded.shape,
        'size_C': Cb_padded.shape
    }


def jpeg_decode(encoded_data, q_y, q_c):
    height, width = encoded_data['size']
    size_Y = encoded_data['size_Y']
    size_C = encoded_data['size_C']

    # Decode each channel
    Y_padded = jpeg_decode_channel(encoded_data['Y'], q_y, *size_Y)
    Cb_padded = jpeg_decode_channel(encoded_data['Cb'], q_c, *size_C)
    Cr_padded = jpeg_decode_channel(encoded_data['Cr'], q_c, *size_C)

    # Chroma upsampling
    Cb_upsampled = chroma_upsample(Cb_padded, size_Y[0], size_Y[1])
    Cr_upsampled = chroma_upsample(Cr_padded, size_Y[0], size_Y[1])

    # Crop to original image size
    Y = Y_padded[:height, :width]
    Cb = Cb_upsampled[:height, :width]
    Cr = Cr_upsampled[:height, :width]

    # Stack channels and convert back to RGB
    ycbcr_recon = np.stack((Y, Cb, Cr), axis=-1)
    rgb_recon = ycbcr_to_rgb(ycbcr_recon)

    return rgb_recon


def calculate_psnr(original, reconstructed):
    # Convert images to float32 for precision
    original = original.astype(np.float32)
    reconstructed = reconstructed.astype(np.float32)
    mse = np.mean((original - reconstructed) ** 2)
    if mse == 0:
        return float('inf')
    PIXEL_MAX = 255.0
    psnr_value = 20 * np.log10(PIXEL_MAX / np.sqrt(mse))
    return psnr_value


def calculate_ssim(original, reconstructed):
    # Ensure images are in grayscale
    if original.ndim == 3 and original.shape[2] == 3:
        original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    else:
        original_gray = original
    if reconstructed.ndim == 3 and reconstructed.shape[2] == 3:
        reconstructed_gray = cv2.cvtColor(reconstructed, cv2.COLOR_BGR2GRAY)
    else:
        reconstructed_gray = reconstructed

    # Convert images to float32
    original_gray = original_gray.astype(np.float32)
    reconstructed_gray = reconstructed_gray.astype(np.float32)

    # Constants for SSIM calculation
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    # Compute means
    mu1 = cv2.GaussianBlur(original_gray, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(reconstructed_gray, (11, 11), 1.5)

    # Compute variances and covariances
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(original_gray * original_gray, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(reconstructed_gray * reconstructed_gray, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(original_gray * reconstructed_gray, (11, 11), 1.5) - mu1_mu2

    # SSIM calculation
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    ssim_value = ssim_map.mean()
    return ssim_value


def AWGNChannel(image, snr_db):
    """
    Adds Additive White Gaussian Noise (AWGN) to an image.

    Parameters:
    - image: Input image (NumPy array).
    - snr_db: Desired Signal-to-Noise Ratio in decibels (dB).

    Returns:
    - noisy_image: Image corrupted with AWGN.
    """
    # Convert image to float32
    image = image.astype(np.float32)

    # Calculate signal power and noise variance
    signal_power = np.mean(image ** 2)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_variance = signal_power / snr_linear

    # Generate Gaussian noise
    noise = np.random.normal(0, np.sqrt(noise_variance), image.shape)

    # Add noise to the image
    noisy_image = image + noise

    # Clip the values to valid range [0, 255] and convert back to uint8
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)

    return noisy_image

def AWGNChannelEncodedData(encoded_data, snr_db):
    """
    Adds Additive White Gaussian Noise (AWGN) to the quantized DCT coefficients.

    Parameters:
    - encoded_data: Dictionary containing encoded quantized DCT coefficients.
    - snr_db: Desired Signal-to-Noise Ratio in decibels (dB).

    Returns:
    - noisy_encoded_data: Encoded data with added noise.
    """
    noisy_encoded_data = {}
    for channel in ['Y', 'Cb', 'Cr']:
        encoded_blocks = encoded_data[channel]
        # Convert list of arrays to a 2D NumPy array for processing
        encoded_array = np.array(encoded_blocks)
        # Calculate signal power
        signal_power = np.mean(encoded_array ** 2)
        # Calculate noise variance based on desired SNR
        snr_linear = 10 ** (snr_db / 10.0)
        noise_variance = signal_power / snr_linear
        # Generate Gaussian noise
        noise = np.random.normal(0, np.sqrt(noise_variance), encoded_array.shape)
        # Add noise to the quantized coefficients
        noisy_encoded_array = encoded_array + noise
        # Round back to integers
        noisy_encoded_array = np.round(noisy_encoded_array).astype(np.int32)
        # Flatten back to list of arrays
        noisy_encoded_blocks = [block.flatten() for block in noisy_encoded_array]
        noisy_encoded_data[channel] = noisy_encoded_blocks
    # Copy other metadata
    noisy_encoded_data['size'] = encoded_data['size']
    noisy_encoded_data['size_Y'] = encoded_data['size_Y']
    noisy_encoded_data['size_C'] = encoded_data['size_C']
    return noisy_encoded_data


def main():
    run = wandb.init(name="Eval JPEG + Cubic", project="SRDeepSC")
    with open('southpole_val.json') as f:
        val_data = json.load(f)

    q_y = np.array([
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99]
    ])

    q_c = np.array([
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99]
    ])
    test_snr_range = np.arange(-6, 19, 3)
    for test_snr in test_snr_range:
        total_psnr = 0.0
        total_ssim = 0.0
        for item in val_data:
            lr_path, hr_path = item['lr'], item['hr']
            lr_image = cv2.imread(lr_path)
            hr_image = cv2.imread(hr_path)
            encoded_data = jpeg_encode(lr_image, q_y, q_c)

            noisy_image = AWGNChannelEncodedData(encoded_data, test_snr)
            reconstructed_image = jpeg_decode(noisy_image, q_y, q_c)
            reconstructed_image = cv2.resize(reconstructed_image, (795, 795), interpolation=cv2.INTER_CUBIC)
            psnr_value = calculate_psnr(hr_image, reconstructed_image)
            ssim_value = calculate_ssim(hr_image, reconstructed_image)
            total_psnr += psnr_value
            total_ssim += ssim_value
        avg_psnr = total_psnr / len(val_data)
        avg_ssim = total_ssim / len(val_data)
        print(f"SNR: {test_snr}, PSNR: {avg_psnr}, SSIM: {avg_ssim}")
        run.log({'SNR': test_snr, 'PSNR': avg_psnr, 'SSIM': avg_ssim})



if __name__ == '__main__':
    main()

