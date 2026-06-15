import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import urllib.request
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import cv2
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

def generate_synthetic_scene(width=64, height=64):
    """Generates a vibrant synthetic RGB image of an outdoor landscape (sky, grass, sun, objects)."""
    img = Image.new("RGB", (width, height), color=(135, 206, 250)) # Sky blue
    draw = ImageDraw.Draw(img)
    
    # Grass at the bottom
    draw.rectangle([0, height // 2, width, height], fill=(34, 139, 34))
    
    # Sun in the sky (vibrant yellow)
    sun_x = np.random.randint(10, width - 10)
    sun_y = np.random.randint(6, height // 2 - 8)
    r = np.random.randint(5, 9)
    draw.ellipse([sun_x - r, sun_y - r, sun_x + r, sun_y + r], fill=(255, 223, 0))
    
    # House or shape on the grass (sometimes)
    if np.random.rand() < 0.7:
        house_w = np.random.randint(8, 15)
        house_h = np.random.randint(8, 15)
        hx = np.random.randint(5, width - house_w - 5)
        hy = np.random.randint(height // 2 + 2, height - house_h - 2)
        
        # House base (red)
        draw.rectangle([hx, hy, hx + house_w, hy + house_h], fill=(220, 20, 60))
        
        # Roof (brown triangle)
        draw.polygon([
            (hx, hy), 
            (hx + house_w // 2, hy - house_h // 2), 
            (hx + house_w, hy)
        ], fill=(139, 69, 19))
        
    # Tree (sometimes)
    if np.random.rand() < 0.6:
        tx = np.random.randint(5, width - 10)
        ty = np.random.randint(height // 2 + 5, height - 12)
        # Trunk (brown line)
        draw.line([tx, ty, tx, ty + 10], fill=(101, 67, 33), width=2)
        # Foliage (dark green circle)
        tr = np.random.randint(4, 7)
        draw.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=(0, 100, 0))

    return np.array(img, dtype=np.float32) / 255.0

def create_dataset_arrays(num_samples=1000, width=64, height=64):
    """Creates a dataset of synthetic RGB images."""
    dataset = []
    for _ in range(num_samples):
        img = generate_synthetic_scene(width, height)
        dataset.append(img)
    return np.array(dataset, dtype=np.float32)

def rgb_to_lab(batch_rgb):
    """Converts a batch of RGB images [0, 1] to normalized LAB channels.
    L is normalized to [0, 1] (divided by 100.0), and ab is normalized to [-1, 1] (divided by 128.0).
    """
    N, H, W, _ = batch_rgb.shape
    batch_L = np.zeros((N, H, W, 1), dtype=np.float32)
    batch_ab = np.zeros((N, H, W, 2), dtype=np.float32)
    
    for i in range(N):
        lab = cv2.cvtColor(batch_rgb[i], cv2.COLOR_RGB2LAB)
        batch_L[i] = lab[:, :, 0:1] / 100.0
        batch_ab[i] = lab[:, :, 1:] / 128.0
        
    return batch_L, batch_ab

def lab_to_rgb(batch_L, batch_ab):
    """Reconstructs RGB images [0, 1] from normalized L [0, 1] and ab [-1, 1] channels."""
    N, H, W, _ = batch_L.shape
    batch_rgb = np.zeros((N, H, W, 3), dtype=np.float32)
    
    for i in range(N):
        L_denorm = batch_L[i] * 100.0
        ab_denorm = batch_ab[i] * 128.0
        lab = np.concatenate([L_denorm, ab_denorm], axis=-1)
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        batch_rgb[i] = np.clip(rgb, 0.0, 1.0)
        
    return batch_rgb

def build_unet(input_shape=(64, 64, 1)):
    """Builds a simplified U-Net architecture for colorization."""
    inputs = layers.Input(shape=input_shape)
    
    # Encoder (Contracting Path)
    # Block 1 (64x64 -> 32x32)
    conv1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    conv1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(conv1)
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)
    
    # Block 2 (32x32 -> 16x16)
    conv2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(pool1)
    conv2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(conv2)
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)
    
    # Block 3 (16x16 -> 8x8)
    conv3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(pool2)
    conv3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(conv3)
    pool3 = layers.MaxPooling2D(pool_size=(2, 2))(conv3)
    
    # Bottleneck (8x8)
    conv4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(pool3)
    conv4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(conv4)
    
    # Decoder (Expanding Path with Skip Connections)
    # Block 5 (8x8 -> 16x16)
    up5 = layers.UpSampling2D(size=(2, 2))(conv4)
    concat5 = layers.concatenate([up5, conv3], axis=-1)
    conv5 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(concat5)
    conv5 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(conv5)
    
    # Block 6 (16x16 -> 32x32)
    up6 = layers.UpSampling2D(size=(2, 2))(conv5)
    concat6 = layers.concatenate([up6, conv2], axis=-1)
    conv6 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(concat6)
    conv6 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(conv6)
    
    # Block 7 (32x32 -> 64x64)
    up7 = layers.UpSampling2D(size=(2, 2))(conv6)
    concat7 = layers.concatenate([up7, conv1], axis=-1)
    conv7 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(concat7)
    conv7 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(conv7)
    
    # Output Layer: predicts 2 channels (ab) in range [-1, 1] via tanh activation
    outputs = layers.Conv2D(2, (1, 1), activation='tanh')(conv7)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="unet_colorizer")
    return model

def download_test_image(image_url, local_path):
    """Downloads a vivid color test image to evaluate out-of-domain colorization."""
    if os.path.exists(local_path):
        print(f"Test image already exists at: {local_path}")
        return local_path
        
    print(f"Downloading test image from: {image_url}...")
    try:
        req = urllib.request.Request(
            image_url, 
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req) as response, open(local_path, 'wb') as out_file:
            out_file.write(response.read())
        print("Test image downloaded successfully.")
        return local_path
    except Exception as e:
        print(f"Failed to download test image ({e}). Creating synthetic fallback test image...")
        fallback_path = "fallback_test.jpg"
        # Create a clean red poinsettia flower-like synthetic shape
        img = Image.new("RGB", (128, 128), color=(240, 240, 240)) # Off-white background
        draw = ImageDraw.Draw(img)
        # Green leaves
        draw.ellipse([20, 50, 108, 78], fill=(46, 139, 87)) # horizontal leaf
        draw.ellipse([50, 20, 78, 108], fill=(46, 139, 87)) # vertical leaf
        # Red flower petals
        draw.ellipse([34, 34, 94, 94], fill=(220, 20, 60))
        # Yellow flower center
        draw.ellipse([54, 54, 74, 74], fill=(255, 165, 0))
        img.save(fallback_path)
        print(f"Synthetic fallback test image saved to: {fallback_path}")
        return fallback_path

def main():
    print("====================================================")
    print("Project 26: Image Colorization using U-Net")
    print("Goal: Predict ab color channels in LAB space from L (grayscale) channel")
    print("====================================================\n")

    # 1. Prepare Synthetic Landscape Dataset
    print("Generating synthetic color landscapes...")
    rgb_train = create_dataset_arrays(num_samples=800)
    rgb_val = create_dataset_arrays(num_samples=200)
    print(f"Generated {rgb_train.shape[0]} training and {rgb_val.shape[0]} validation images.")

    # Convert to LAB channels
    L_train, ab_train = rgb_to_lab(rgb_train)
    L_val, ab_val = rgb_to_lab(rgb_val)
    print(f"L (Grayscale) input shape: {L_train.shape}")
    print(f"ab (Color) target shape: {ab_train.shape}")

    # 2. Build and Compile the U-Net Model
    print("\nBuilding U-Net colorizer model...")
    unet = build_unet(input_shape=(64, 64, 1))
    unet.summary()

    unet.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mean_squared_error"
    )

    # 3. Train the Model
    print("\nTraining U-Net colorization model...")
    unet.fit(
        L_train, ab_train,
        validation_data=(L_val, ab_val),
        epochs=15,
        batch_size=32,
        verbose=1
    )

    # 4. Prepare Evaluation Samples
    print("\nEvaluating and colorizing test images...")
    # Select two synthetic validation samples
    test_indices = [5, 42]
    eval_L = L_val[test_indices]
    eval_ab_gt = ab_val[test_indices]
    eval_rgb_gt = rgb_val[test_indices]

    # Download a real-world test image (Poinsettia Flower)
    flower_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e7/Red_Point_Poinsettia_Flower.jpg/320px-Red_Point_Poinsettia_Flower.jpg"
    flower_path = "test_color.jpg"
    flower_file = download_test_image(flower_url, flower_path)
    
    # Load and resize real-world test image
    flower_img = cv2.imread(flower_file)
    flower_rgb = cv2.cvtColor(flower_img, cv2.COLOR_BGR2RGB)
    flower_resized = cv2.resize(flower_rgb, (64, 64), interpolation=cv2.INTER_AREA)
    flower_resized = flower_resized.astype(np.float32) / 255.0
    
    # Convert real image to LAB
    flower_L, flower_ab_gt = rgb_to_lab(np.expand_dims(flower_resized, axis=0))
    
    # Concatenate synthetic and real validation inputs
    eval_L = np.concatenate([eval_L, flower_L], axis=0)
    
    # 5. Run U-Net Colorization Inference
    pred_ab = unet.predict(eval_L)

    # Reconstruct RGB color images from inputs and predictions
    colorized_rgb = lab_to_rgb(eval_L, pred_ab)

    # Create grayscale representation for display (3 channels duplicate of L)
    grayscale_disp = np.concatenate([eval_L, eval_L, eval_L], axis=-1)

    # 6. Save Plot Side-By-Side Visualizations
    print("\nGenerating visual comparison plot...")
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    
    titles = ["Grayscale Input (L)", "U-Net Colorized", "Ground Truth RGB"]
    
    # Row labels (Synthetic vs Real)
    row_labels = ["Synthetic Land 1", "Synthetic Land 2", "Poinsettia Flower"]
    
    for r in range(3):
        # Column 1: Grayscale Input
        axes[r, 0].imshow(grayscale_disp[r])
        axes[r, 0].axis("off")
        if r == 0:
            axes[r, 0].set_title(titles[0], fontsize=12, fontweight="bold", pad=8)
        axes[r, 0].text(-12, 32, row_labels[r], rotation=90, va="center", ha="center", fontsize=10, fontweight="bold")
            
        # Column 2: U-Net Colorized Output
        axes[r, 1].imshow(colorized_rgb[r])
        axes[r, 1].axis("off")
        if r == 0:
            axes[r, 1].set_title(titles[1], fontsize=12, fontweight="bold", pad=8)
            
        # Column 3: Ground Truth RGB
        if r < 2:
            axes[r, 2].imshow(eval_rgb_gt[r])
        else:
            axes[r, 2].imshow(flower_resized)
        axes[r, 2].axis("off")
        if r == 0:
            axes[r, 2].set_title(titles[2], fontsize=12, fontweight="bold", pad=8)

    plt.tight_layout()
    output_filename = "colorization_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"Success! Side-by-side colorization visualization saved as '{output_filename}'.")
    print("====================================================")

if __name__ == "__main__":
    main()
