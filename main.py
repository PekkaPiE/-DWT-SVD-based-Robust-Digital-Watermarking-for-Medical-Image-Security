import cv2
import numpy as np
import pywt
from skimage.metrics import structural_similarity as SSIM
import matplotlib.pyplot as plt
from skimage import exposure

# Define normalized_cross_correlation function
def normalized_cross_correlation(watermark_image, watermark_extracted):
    # Calculate mean values
    Wbar = np.mean(watermark_image)
    Ewbar = np.mean(watermark_extracted)
    # Calculate the numerator
    numerator = np.sum((watermark_image - Wbar) * (watermark_extracted - Ewbar))
    # Calculate the denominators
    denominator_W = np.sum((watermark_image - Wbar)**2)
    denominator_Ew = np.sum((watermark_extracted - Ewbar)**2)
    # Calculate the NCC
    ncc = numerator / (np.sqrt(denominator_W) * np.sqrt(denominator_Ew))
    return ncc

#=================EMBEDDEDING===============

# Read the original image 
original_image = cv2.imread('c:\My_Project_work\original\Pepper.tiff', cv2.IMREAD_GRAYSCALE)

# Read the watermark image 
watermark_image = cv2.imread('c:\My_Project_work\watermark\Clock.tiff', cv2.IMREAD_GRAYSCALE)

# Perform DWT on original image
LL, (LH, HL, HH) = pywt.dwt2(original_image, 'haar')

# Apply SVD on LL band of DWT of original image
U_LL, S_LL, Vt_LL = np.linalg.svd(LL)

# print(U_LL.shape)
# print(S_LL.shape)
# print(Vt_LL.shape)

# Apply SVD on watermark image
U_wm, S_wm, Vt_wm = np.linalg.svd(watermark_image)

# Choose scaling factor for embedding
alpha = 0.015

#=================ENCRYPTION=================

y_max = 1000
y_min = 0

# Encoding U_wm and Vt_wm using chaotic system and logistic maps
x_umax = np.amax(U_wm)
x_vmin = np.amin(Vt_wm)
x_vmax = np.amax(U_wm)
x_umin = np.amin(Vt_wm)

U0 = np.empty(U_wm.shape)
VT0 = np.empty(Vt_wm.shape)

# print(U0.shape)
# print(VT0.shape)

# Operation to make U0 matrix
for r in range(U_wm.shape[0]):
    for c in range(U_wm.shape[1]):
        U0[r,c] = round((U_wm[r,c] -x_umin)*((y_max-y_min)/(x_umax-x_umin)))


# Operation to make VT0 matrix
for r in range(Vt_wm.shape[0]):
    for c in range(Vt_wm.shape[1]):
        VT0[r,c] = round((Vt_wm[r,c] -x_vmin)*((y_max-y_min)/(x_vmax-x_vmin)))


# Making of the second matrix
# Define the parameters of the Logistic map
x0 = 0.1 # initial value of x
y0 = 0.1 # initial value of y
a = 3.8 # parameter a
b = 3.8 # parameter b
n = 256 # length of the vectors
h = pow(10, 14) # value to give 10^14 later in the code

# Intitialise & then transform the vectors x, y into n x n vector form 
x = np.full(n*n, x0)
y = np.full(n*n, y0)

# Iterate the Logistic map to generate the vectors[^1^][1]
for i in range(1, n*n):
  x[i] = (((a * x[i-1]) * (1 - x[i-1])) * h  % y_max)
  y[i] = (((b * y[i-1]) * (1 - y[i-1])) * h  % y_max)


U_lm = x.reshape(n,n)
Vt_lm = y.reshape(n,n)

# XOR operation
resultU = np.bitwise_xor(U0.flatten().astype(int), U_lm.flatten().astype(int))
resultVt = np.bitwise_xor(VT0.flatten().astype(int), Vt_lm.flatten().astype(int))

U_w1 = resultU.reshape(U0.shape)
Vt_w1 = resultVt.reshape(VT0.shape)

# print(U_w1.shape)
# print(Vt_w1.shape)
# print(Vt_LL.shape)



#=================ENCRYPTION=================



# Add singular values of LL band of original image and watermark image
S_watermarked = S_LL + alpha* S_wm

# Reconstruct LL band of watermarked image using modified singular values
LL_watermarked = U_LL @ np.diag(S_watermarked) @ Vt_LL

# Reconstruct watermarked image using inverse DWT
watermarked_image = pywt.idwt2((LL_watermarked, (LH, HL, HH)), 'haar')
watermarked_image = np.uint8(watermarked_image)

# Save watermarked image
cv2.imwrite('C:\My_Project_work\watermarked_image.tiff', watermarked_image)


#++++++++++++++++ ATTACKS ++++++++++++++++



#Blurring
# wi = cv2.GaussianBlur(watermarked_image, (1, 1), 0)


# # contrast 
# contrast = 20. # Contrast control ( 0 to 127)
# brightness = 50. # Brightness control (0-100)
# wi = cv2.addWeighted( watermarked_image, contrast, watermarked_image, 0, brightness)
# wi = np.array(watermarked_image)


# #Rotation
# angle = 0.01
# height, width = watermarked_image.shape[:2]
# center = (width // 2, height // 2)
# rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
# wi = cv2.warpAffine(watermarked_image, rotation_matrix, (width, height))


# Gausian noise
# mean = 0
# std_deviation = 1
# noise = np.random.normal(mean, std_deviation, watermarked_image.shape)
# wi = watermarked_image + noise


#Salt and pepper noise
# noise_density = 0.001  # Adjust the density as needed
# height, width = watermarked_image.shape
# total_pixels = height * width
# num_noise_pixels = int(noise_density * total_pixels)
# salt_positions = [(np.random.randint(0, height), np.random.randint(0, width)) for _ in range(num_noise_pixels)]
# pepper_positions = [(np.random.randint(0, height), np.random.randint(0, width)) for _ in range(num_noise_pixels)]

# for (y, x) in salt_positions:
    # watermarked_image[y, x] = 255  # Set to white (salt)
# for (y, x) in pepper_positions:
    # watermarked_image[y, x] = 0  # Set to black (pepper)


# ===============Watermark extraction from watermarked image===================

# Perform DWT on watermarked image
LL_wm, (_, _, _) = pywt.dwt2(watermarked_image, 'haar')

# Apply SVD on LL band of DWT of watermarked image
U_LL_wm, S_LL_wm, Vt_LL_wm = np.linalg.svd(LL_wm)

# Extract watermark by subtracting original singular values from watermarked singular values
S_extracted = (S_LL_wm - S_LL) / alpha



#=================DECRYPTION=================


# Define the parameters of the Logistic map
x0 = 0.1  # initial value of x
y0 = 0.1  # initial value of y
a = 3.8   # parameter a
b = 3.8   # parameter b
n = 256   # length of the vectors
h = pow(10, 14)  # value to give 10^14 later in the code

# Intitialise & then transform the vectors x, y into n x n vector form 
x = np.full(n * n, x0)
y = np.full(n * n, y0)

# Iterate the Logistic map to generate the vectors
for i in range(1, n * n):
    x[i] = (((a * x[i - 1]) * (1 - x[i - 1])) * h) % y_max
    y[i] = (((b * y[i - 1]) * (1 - y[i - 1])) * h) % y_max

U_lm = x.reshape(n, n)
Vt_lm = y.reshape(n, n)

# XOR operation to get U0 and VT0
resultU = np.bitwise_xor(U_w1.flatten().astype(int), U_lm.flatten().astype(int))
resultVt = np.bitwise_xor(Vt_w1.flatten().astype(int), Vt_lm.flatten().astype(int))

U0 = resultU.reshape(U_w1.shape)
VT0 = resultVt.reshape(Vt_w1.shape)

# Reverse the quantization mapping to get the original U_wm and Vt_wm
U_wm = U0 * ((x_umax - x_umin) / (y_max - y_min)) + x_umin
Vt_wm = VT0 * ((x_vmax - x_vmin) / (y_max - y_min)) + x_vmin


#=================DECRYPTION=================



# Reconstruct watermark using extracted singular values
watermark_extracted = U_wm @ np.diag(S_extracted) @ Vt_wm


# Clip values to ensure they are within valid range for images
watermark_extracted = np.uint8(watermark_extracted)

# Save the extracted watermark image
cv2.imwrite('C:\My_Project_work\extracted_watermark.tiff', watermark_extracted)


#=================CALCULATE THE VALUES=================


# PSNR Calculation
psnr_val = cv2.PSNR(original_image,watermarked_image)

# SSIM Calculation
ssim_val = SSIM(original_image, watermarked_image, full = False)

# MSE Calculation
mse_val = np.mean((original_image - watermarked_image) ** 2)

# Bit Error Rate (BER) Calculation
ber_val = np.sum(np.bitwise_xor(original_image.flatten(), watermarked_image.flatten())) / original_image.size

# Structural Content Preservation Index (SCPI) Calculation
scpi_val = np.sum(np.abs(original_image - watermarked_image)) / np.sum(np.abs(original_image))

# Normalized Cross-Correlation (NCC) Calculation
ncc_val = normalized_cross_correlation(watermark_image, watermark_extracted)

# watermark_extracted = cv2.resize(watermark_extracted, (watermark_image.shape[1], watermark_image.shape[0]))
# watermark_image = watermark_image.astype(np.float32)
# watermark_extracted = watermark_extracted.astype(np.float32)
# mean_original = np.mean(watermark_image)
# mean_watermark = np.mean(watermark_extracted)
# cross_corr = np.sum((watermark_image - mean_original) * (watermark_extracted - mean_watermark))
# std_original = np.std(watermark_image)
# std_watermark = np.std(watermark_extracted)
# normalized_corr_val = cross_corr / (std_original * std_watermark)
# nc_val = np.clip(normalized_corr_val, -1, 1)

print("The value of PSNR:", psnr_val)
print("The value of SSIM:", ssim_val)
print("The value of MSE:", mse_val)
print("The value of BER:", ber_val)
print("The value of SCPI:", scpi_val)
print("The value of NCC:", ncc_val)

print("Images are stored Successfully\n")
