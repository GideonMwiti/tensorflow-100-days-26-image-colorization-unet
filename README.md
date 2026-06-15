# Project 26: Image Colorization using U-Net

This project implements an image colorization pipeline using a simplified U-Net architecture. Given a grayscale image (the `L` channel in LAB color space), the U-Net predicts the color information (the `ab` channels). Recombining the original `L` channel and predicted `ab` channels restores the full color image.

## Results Visualizer

![Results](colorization_results.png)

## Theoretical Overview

### U-Net Architecture
U-Net is a convolutional autoencoder originally developed for biomedical image segmentation. It consists of:
1. **Contracting Path (Encoder):** Stacked Conv2D and MaxPooling layers that downsample spatial dimensions while increasing channel depth, capturing localized context.
2. **Expanding Path (Decoder):** UpSampling2D layers that restore spatial dimensions, followed by convolution layers.
3. **Skip Connections:** Concatenates encoder feature maps directly with decoder feature maps at matching resolutions. This allows high-frequency spatial details (edges, borders) to bypass the bottleneck and directly help the decoder reconstruct fine textures.

For colorization, a U-Net is extremely effective because the shape and texture of objects (e.g. grass texture, round sun shape) are passed through skip connections, telling the decoder exactly where to apply specific colors.

### CIE LAB Color Space
Instead of directly predicting RGB channels, training in the LAB color space separates luminance (`L`) from chrominance (`ab`):
- `L` (Lightness): Grayscale channel, used as the model's input.
- `a` (Green-Red): Color channel.
- `b` (Blue-Yellow): Color channel.

This simplifies the task significantly, as the model only has to predict 2 channels (`ab`) instead of 3 (`RGB`), and the structural details of the image are preserved perfectly in the `L` channel.

## Running the Pipeline

### Prerequisites
Make sure TensorFlow, NumPy, OpenCV, Pillow, and Matplotlib are installed:
```bash
pip install tensorflow numpy opencv-python pillow matplotlib
```

### Run
To generate the synthetic landscape dataset, compile/train the U-Net, and colorize the test images, run:
```bash
python main.py
```

Upon completion, `colorization_results.png` will show a side-by-side comparison panel containing `[Grayscale Input | U-Net Colorized | Ground Truth RGB]` for both synthetic scenes and real-world test images.
