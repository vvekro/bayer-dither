import numpy as np
import cv2 as cv
import sys
import os
from cv2.typing import MatLike
import numpy.typing as npt

def load_image(address: str, resolution: int) -> MatLike:
    """Load an image and crop to dimensions divisible by resolution."""
    image = cv.imread(address)
    if image is None:
        sys.exit("no image found")

    height, width = image.shape[:2]
    new_h = (height // resolution) * resolution
    new_w = (width // resolution) * resolution
    start_y = (height - new_h) // 2
    start_x = (width - new_w) // 2
    image = image[start_y:start_y + new_h, start_x:start_x + new_w]

    # scale down to ~1080p
    height, width = image.shape[:2]
    scale = min(1080 / height, 1920 / width)
    if scale < 1:
        image = cv.resize(image, (int(width * scale), int(height * scale)), interpolation=cv.INTER_AREA)
        # re-crop to be divisible by resolution after resize
        height, width = image.shape[:2]
        new_h = (height // resolution) * resolution
        new_w = (width // resolution) * resolution
        image = image[:new_h, :new_w]

    return image

def show_image(image: MatLike) -> None:
    """Display an image in a window and wait for a keypress."""
    cv.imshow("img_window", image)
    k = cv.waitKey(0)
    if k == ord('s'):
        i = 0
        while os.path.exists(f"output_{i}.png"):
            i += 1
        cv.imwrite(f"output_{i}.png", image)

def generate_bayer_mask(size: int) -> npt.NDArray[np.float64]:
    def recurse(n: int) -> npt.NDArray[np.float64]:
        if n == 1:
            return np.array([[0.0]])
        m = recurse(n // 2)
        return np.block([[4*m + 0, 4*m + 2],
                         [4*m + 3, 4*m + 1]])
    return recurse(size) / (size * size) * 100

def adjust_image(image: MatLike, resolution: int, brightness_range: tuple[float, float] = (0, 255)) -> MatLike:
    # turn image grayscale
    greyscale = image.mean(axis=2)
    # downscale to dithering resolution
    height, width = greyscale.shape
    blocks = greyscale.reshape(height//resolution, resolution, width//resolution, resolution)
    blocks = blocks.transpose(0, 2, 1, 3)
    avg = blocks.mean(axis = (2,3))
    low, high = brightness_range
    normalized = np.clip((avg - low) / (high - low) * 100, 0, 100)
    return normalized

def dither(image: MatLike, resolution: int, brightness_range: tuple[float, float] = (0, 255)) -> MatLike:
    mask = generate_bayer_mask(resolution)
    brightness = adjust_image(image, resolution, brightness_range)
    height, width = brightness.shape
    output = np.zeros((height * resolution, width * resolution), dtype=np.uint8)
    for row in range(height):
        for col in range(width):
            patch = (brightness[row, col] > mask).astype(np.uint8) * 255
            output[row*resolution:(row+1)*resolution,
                   col*resolution:(col+1)*resolution] = patch
    return output

def main():
    address = "SNY06137.JPG"
    resolution = 8
    image = load_image(address, resolution)
    brightness_range = (25, 230)
    dithered_image = dither(image, resolution, brightness_range)
    show_image(dithered_image)

if __name__ == "__main__":
    main()
