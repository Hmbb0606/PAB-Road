# import cv2 as cv
import numpy as np
import torch


img1 = torch.tensor([[0, 0, 0, 1, 1, 0],
                     [0, 0, 0, 1, 0, 1],
                     [0, 0, 0, 0, 1, 0],
                     [0, 0, 0, 1, 0, 1],
                     [0, 1, 0, 0, 1, 1],
                     [0, 0, 0, 0, 0, 0]])

img2 = torch.tensor([[0, 2, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0, 0],
                     [0, 0, 0, 2, 2, 0],
                     [0, 2, 0, 0, 2, 2],
                     [0, 0, 0, 0, 0, 2]])

# result: torch.tensor([[1, 0, 0, 0, 0, 0],   2: [0, 0]
#                       [0, 0, 0, 0, 1, 0],   1: [1, 4]
#                       [0, 0, 0, 0, 0, 0],
#                       [0, 0, 0, 0, 0, 0],
#                       [0, 1, 0, 0, 1, 0],   3:[4, 1]  2-3:[4, 4]
#                       [0, 0, 0, 0, 0, 0]])


def patch_point(img, patch):
    image = np.zeros([len(img[0]), len(img[1])])
    for xpoint in range(0, len(img[0]), patch):
        for ypoint in range(0, len(img[1]), patch):
            img_patch = img[xpoint:xpoint+patch, ypoint:ypoint+patch]
            exist_key_points_1 = np.argwhere(img_patch == 1)
            exist_key_points_2 = np.argwhere(img_patch == 2)
            # 有道路像素，无关键点
            if exist_key_points_1.size != 0 | exist_key_points_2.size == 0:
                relative_indices = np.mean(np.argwhere(img_patch == 1))
                relative_indices = np.round(relative_indices)
                absolute_indices = relative_indices + [xpoint, ypoint]
                image[int(absolute_indices[0]), int(absolute_indices[1])] = 1
            # 无道路像素，有关键点
            if exist_key_points_1.size == 0 | exist_key_points_2.size != 0:
                relative_indices = np.mean(np.argwhere(img_patch == 2))
                relative_indices = np.round(relative_indices)
                absolute_indices = relative_indices + [xpoint, ypoint]
                image[int(absolute_indices[0]), int(absolute_indices[1])] = 1
            # 有道路像素，有关键点
            if exist_key_points_1.size != 0 | exist_key_points_2.size != 0:
                relative_indices = np.mean(np.argwhere(img_patch == 2))
                relative_indices = np.round(relative_indices)
                absolute_indices = relative_indices + [xpoint, ypoint]
                image[int(absolute_indices[0]), int(absolute_indices[1])] = 1
    return image

if __name__ == "__main__":
    img1 = img1.numpy()
    img2 = img2.numpy()
    img = img1 + img2
    img[img == 3] = 2
    image = patch_point(img, patch=3)
    print(image)
