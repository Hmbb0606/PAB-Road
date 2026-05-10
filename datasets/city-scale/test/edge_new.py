import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
import h5py
import os
from tqdm import tqdm
import scipy.io as scio
from PIL import Image

def find_close_pairs(list_1, list_2):
    for i in range(len(list_1)):
        for j in range(len(list_2)):
            if abs(list_1[i]-list_2[j]) <= 1:
                return 1
            else:
                return 0


def Edge_label(patch, path, img_size):
    for img in tqdm(os.listdir(path)):
        edge_label = torch.zeros([8, int(img_size / patch), int(img_size / patch)])
        img_name = img[:-4]
        # print(path+img)
        img = cv.imread(path + img)

        img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        img[img==255] = 1
        img = torch.from_numpy(img)
        img = F.pad(img, [patch, patch, patch, patch])
        img = img.detach().numpy()
        k1 = -1
        k2 = -1
        # print(img.shape)
        # print("int(img_size / patch) = ", int(img_size / patch))
        for i in range(patch, len(img[0])-patch, patch):
            k1 += 1
            for j in range(patch, len(img[0])-patch, patch):
                k2 += 1
                k2 = k2 % int(img_size / patch)

                # P1
                if int(img[i][j]) == 1 and int(img[i-1][j-1]) == 1 and int(img[i-2][j-2]) == 1 \
                        and int(img[i-3][j-3]) == 1:
                    edge_label[0][k1][k2] = 1
                if int(img[i][j]) == 1 and int(img[i-1][j-1]) == 1 and int(img[i-2][j-2]) == 1 \
                        and int(img[i+1][j+1]) == 1:
                    edge_label[0][k1][k2] = 1
                if int(img[i][j]) == 1 and int(img[i-1][j-1]) == 1 and int(img[i+1][j+1]) == 1 \
                        and int(img[i+2][j+2]) == 1:
                    edge_label[0][k1][k2] = 1

                # P2
                origin_line = img[i, j:j+patch] # [1 1 1 0]
                # print(origin_line)
                # print(origin_line.shape)
                target_line = img[i-1, j:j+patch]
                # print(j+patch-1)
                # road_pixel_pairs = 0
                # # print(origin_line)
                # for x in range(len(origin_line)):
                #     if origin_line[x] == 1 and target_line[x] == 1:
                #         road_pixel_pairs += 1
                # if road_pixel_pairs >= 1 and road_pixel_pairs <= 2:
                #     edge_label[1][k1][k2] = 1
                origin_line_road = np.where(origin_line==1) # (array([0, 1, 2], dtype=int64),) 获取到的是位置的索引

                target_line_road = np.where(target_line==1)
                if origin_line_road[0].size != 0 and target_line_road[0].size != 0:
                    for x in range(len(origin_line_road[0])):
                        for y in range(len(target_line_road[0])):
                            if abs(x-y) >=0 and abs(x-y) <= 1:
                                edge_label[1][k1][k2] = 1


                # P3
                if int(img[i][j+patch-1]) == 1 and int(img[i-1][j+patch]) == 1 and \
                        int(img[i-2][j+patch+1]) == 1 and int(img[i-3][j+patch+2]) == 1:
                    edge_label[2][k1][k2] = 1
                if int(img[i][j+patch-1]) == 1 and int(img[i-1][j+patch]) == 1 and \
                        int(img[i-2][j+patch+1]) == 1 and int(img[i+1][j+patch-2]) == 1:
                    edge_label[2][k1][k2] = 1
                if int(img[i][j+patch-1]) == 1 and int(img[i-1][j+patch]) == 1 and \
                        int(img[i+1][j+patch-2]) == 1 and int(img[i+2][j+patch-3]) == 1:
                    edge_label[2][k1][k2] = 1

                # P4
                origin_line = img[i:i+patch, j+patch-1]
                target_line = img[i:i+patch, j+patch]
                # road_pixel_pairs = 0
                # for x in range(len(origin_line)):
                #     if origin_line[x] == 1 and target_line[x] == 1:
                #         road_pixel_pairs += 1
                # if road_pixel_pairs >= 1 and road_pixel_pairs <= 2:
                #     edge_label[3][k1][k2] = 1
                origin_line_road = np.where(origin_line==1)
                target_line_road = np.where(target_line==1)
                if origin_line_road[0].size != 0 and target_line_road[0].size != 0:
                    for x in range(len(origin_line_road[0])):
                        for y in  range(len(target_line_road[0])):
                            if abs(x-y) >=0 and abs(x-y) <= 1:
                                edge_label[3][k1][k2] = 1

                # P5
                if int(img[i+patch-1][j+patch-1]) == 1 and int(img[i+patch][j+patch]) and \
                    int(img[i+patch+1][j+patch+1]) == 1 and int(img[i+patch+2][j+patch+2]) == 1:
                    edge_label[4][k1][k2] = 1
                if int(img[i+patch-1][j+patch-1]) == 1 and int(img[i+patch][j+patch]) and \
                    int(img[i+patch+1][j+patch+1]) == 1 and int(img[i+patch-2][j+patch-2]) == 1:
                    edge_label[4][k1][k2] = 1
                if int(img[i+patch-1][j+patch-1]) == 1 and int(img[i+patch][j+patch]) and \
                    int(img[i+patch-2][j+patch-2]) == 1 and int(img[i+patch-3][j+patch-3]) == 1:
                    edge_label[4][k1][k2] = 1

                # P6
                origin_line = img[i+patch-1, j:j+patch]
                target_line = img[i+patch, j:j+patch]
                # road_pixel_pairs = 0
                # for x in range(len(origin_line)):
                #     if origin_line[x] == 1 and target_line[x] == 1:
                #         road_pixel_pairs += 1
                # if road_pixel_pairs >= 1 and road_pixel_pairs <= 2:
                #     edge_label[5][k1][k2] = 1
                origin_line_road = np.where(origin_line==1)
                target_line_road = np.where(target_line==1)
                if origin_line_road[0].size != 0 and target_line_road[0].size != 0:
                    for x in range(len(origin_line_road[0])):
                        for y in  range(len(target_line_road[0])):
                            if abs(x-y) >=0 and abs(x-y) <= 1:
                                edge_label[5][k1][k2] = 1

                # P7
                if int(img[i+patch-1][j]) == 1 and int(img[i+patch][j-1]) == 1 and \
                    int(img[i+patch+1][j-2]) == 1 and int(img[i+patch+2][j-3]):
                    edge_label[6][k1][k2] = 1
                if int(img[i+patch-1][j]) == 1 and int(img[i+patch][j-1]) == 1 and \
                    int(img[i+patch+1][j-2]) == 1 and int(img[i+patch-2][j+1]):
                    edge_label[6][k1][k2] = 1
                if int(img[i+patch-1][j]) == 1 and int(img[i+patch][j-1]) == 1 and \
                    int(img[i+patch-2][j+1]) == 1 and int(img[i+patch-3][j+2]):
                    edge_label[6][k1][k2] = 1

                # P8
                origin_line = img[i:i+patch, j]
                target_line = img[i:i+patch, j-1]
                # road_pixel_pairs = 0
                # for x in range(len(origin_line)):
                #     if origin_line[x] == 1 and target_line[x] == 1:
                #         road_pixel_pairs += 1
                # if road_pixel_pairs >= 1 and road_pixel_pairs <= 2:
                #     edge_label[7][k1][k2] = 1
                origin_line_road = np.where(origin_line==1)
                target_line_road = np.where(target_line==1)
                if origin_line_road[0].size != 0 and target_line_road[0].size != 0:
                    for x in range(len(origin_line_road[0])):
                        for y in  range(len(target_line_road[0])):
                            if abs(x-y) >=0 and abs(x-y) <= 1:
                                edge_label[7][k1][k2] = 1


        edge_label = edge_label.numpy()
        scio.savemat("line_train_edges_4_2048/"+img_name+".mat", {'edge_data': edge_label})

    print("finished!")
Edge_label(patch=4, path="/home/wenhai-li/Code/PAB-Road/datasets/city-scale/test/train_labels/", img_size=2048)
