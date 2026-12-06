from PIL import Image, ImageOps
import numpy as np
import random
import os
import uuid


class RandomCropWithValidation:
    def __init__(self, size, save_dir, min_info_ratio=0.1, save_crops=False):
        self.size = size
        self.min_info_ratio = min_info_ratio
        self._saved = 0
        self.save_crops = save_crops
        self.save_dir = os.path.join(save_dir, "validation_crops")

        if self.save_crops:
            os.makedirs(self.save_dir, exist_ok=True)

    def format_image(self, img):
        width, height = img.size

        if width > self.size or height > self.size:
            left = (width - self.size) // 2
            top = (height - self.size) // 2
            right = left + self.size
            bottom = top + self.size
            img = img.crop((left, top, right, bottom))
        else:
            width, height = img.size
            pad_width = max(0, self.size - width)
            pad_height = max(0, self.size - height)

            padding = (
                pad_width // 2,  # Esquerda
                pad_height // 2,  # Superior
                pad_width - pad_width // 2,  # Direita
                pad_height - pad_height // 2  # Inferior
            )

            img = ImageOps.expand(img, padding, fill=(255, 255, 255))

        return img

    def information_ratio(self, crop, tol=10):
        pixels = crop.reshape(-1, crop.shape[-1]).astype(np.int16)
        bg = np.median(pixels, axis=0)  # cor dominante do crop
        differs = np.abs(pixels - bg).max(axis=1) > tol  # algum canal difere além da tolerância
        return differs.mean()

    def find_crop(self, img_array):
        for _ in range(10):
            x = random.randint(0, img_array.shape[1] - self.size)
            y = random.randint(0, img_array.shape[0] - self.size)
            crop = img_array[y:y + self.size, x:x + self.size]

            if self.information_ratio(crop) >= self.min_info_ratio:
                return Image.fromarray(crop)

        return None

    def __call__(self, img):
        crop = self._crop(img)
        if self.save_crops:
            self.save(crop)
        return crop

    def _crop(self, img):
        return_full_img = self.find_crop(np.array(img))

        if return_full_img != None:
            return return_full_img

        bbox = ImageOps.invert(img.convert('RGB')).getbbox()
        trimmed = img.crop(bbox)

        if trimmed.size[0] < self.size or trimmed.size[1] < self.size:
            img_trimmed = self.format_image(trimmed)
            return img_trimmed

        return_crop_img = self.find_crop(np.array(trimmed))

        if return_crop_img != None:
            return return_crop_img

        img_trimmed = self.format_image(trimmed)
        return img_trimmed

    def save(self, img):
        filename = f"crop_{os.getpid()}_{self._saved:06d}_{uuid.uuid4().hex[:8]}.png"
        img.save(os.path.join(self.save_dir, filename))
        self._saved += 1
