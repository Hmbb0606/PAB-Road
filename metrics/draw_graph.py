import os
import torch
import warnings
import cv2 as cv
import numpy as np
import torch.nn.functional as F
import scipy.io as scio
from tqdm import tqdm
from torchvision import transforms
from models.UNet import UNet
from models.dinknet import DinkNet34
from DBSCAN import Clustering


warnings.simplefilter("ignore", (UserWarning, FutureWarning, RuntimeWarning))



def RoadNet(image_path, image, patch):
    image_name = image
    pred_lines = (image_path + image).replace("images_2048", "lines_2048")
    pred_points = (image_path + image).replace("images_2048", "points_2048")
    pred_edges = (image_path + image).replace("images_2048", "edges_2048")
    pred_edges = pred_edges.replace(".png", "")

    # map
    map = cv.imread(image_path + image)
    map2tensor = transforms.functional.to_tensor(map).unsqueeze(0)
    pred_graph = F.pad(map2tensor, [patch, patch, patch, patch])

    # pred lines
    pred_lines = cv.imread(pred_lines)
    pred_lines = cv.cvtColor(pred_lines, cv.COLOR_BGR2GRAY)
    # pred_lines = torch.from_numpy(pred_lines)
    # pred_lines = F.pad(pred_lines, [patch, patch, patch, patch]).numpy()

    # pred points
    pred_points = cv.imread(pred_points)
    pred_points = cv.cvtColor(pred_points, cv.COLOR_BGR2GRAY)
    # pred_points = torch.from_numpy(pred_points)
    # pred_points = F.pad(pred_points, [patch, patch, patch, patch]).numpy()

    # pred_edges
    pred_edges = scio.loadmat(pred_edges)['edge_data']
    # print(pred_edges.shape)


    # if np.where(pred_points == 255)[0].size != 0:
    pred_points = Clustering(pred_points, eps=1, min_samples=5)
    cv.imwrite("point_cluster.png", pred_points)
    # patch2point_image = np.zeros([2048+padding*2, 2048+padding*2])
    patch2point_image = np.zeros([2048+patch, 2048+patch])
    absolute_indices_points = []
    for xpoint in range(patch, len(pred_lines[0]), patch):
        for ypoint in range(patch, len(pred_lines[1]), patch):
            img_lines_patch = pred_lines[xpoint:xpoint + patch, ypoint:ypoint + patch]
            img_points_patch = pred_points[xpoint:xpoint + patch, ypoint:ypoint + patch]
            road_lines = np.where(img_lines_patch == 255)
            road_points = np.where(img_points_patch == 255)
            # 有道路像素
            if road_points[0].size != 0:
                # x_mean = np.int32(np.mean(road_points[0])) + xpoint
                # y_mean = np.int32(np.mean(road_points[1])) + ypoint
                x_mean = road_points[0][0] + xpoint
                y_mean = road_points[1][0] + ypoint
                absolute_indices = (y_mean, x_mean)
                absolute_indices_points.append(absolute_indices)
            else:
                if road_lines[0].size != 0:
                    # print(len(road_points[0]))
                    # relative_indices = np.where(img_patch == 255)
                    # print(relative_indices)
                    x_mean = np.int32(np.mean(road_lines[0])) + xpoint
                    y_mean = np.int32(np.mean(road_lines[1])) + ypoint
                    # x_mean = int(patch/2) + xpoint
                    # y_mean = int(patch/2) + ypoint
                    # print(np.int32(np.mean(road_points[0])))
                    # img[x_mean - 4:x_mean + 4, y_mean - 4:y_mean + 4] = 0
                    absolute_indices = (y_mean, x_mean)
                    # print(x_mean)
                    # cv.rectangle(init_img, absolute_indices, absolute_indices, (255, 255, 255), thickness=1, lineType=4)
                    absolute_indices_points.append(absolute_indices)

    for point in absolute_indices_points:
        cv.rectangle(patch2point_image, (int(point[0]), int(point[1])), (int(point[0]), int(point[1])), (255, 255, 255),
                     thickness=1, lineType=4)

    cv.imwrite("point.png", patch2point_image)
    # init_img = Clustering(init_img, eps=3, min_samples=1)
    # cv.imwrite("point-line_final.png", init_img)
    # init_img = Clustering(init_img)
    # cv.imwrite("777.png", init_img)
    # cv.imwrite("666.png", img)
    # init_img = Clustering(init_img)
    # cv.imwrite("777.png", init_img)
    # return init_img, edges
    return map, pred_graph, image_name, patch2point_image, pred_edges




def generate_graph(image_path, image_size, crop_size, stride, patch, model, threshold):
    for image in tqdm(os.listdir(image_path)):
        # pred_graph = np.zeros([image_size, image_size])
        map, pred_graph, image_name, patch2point_image, pred_edges = RoadNet(image_path, image, patch)
        # patch2point_image = torch.from_numpy(patch2point_image)
        # patch2point_image = F.pad(patch2point_image, [patch, patch, patch, patch])
        #  F1 = 76.20
        for xpoint in range(patch, image_size+patch, stride):
            for ypoint in range(patch, image_size+patch, stride):
        # for xpoint in range(patch, image_size+patch-patch, stride+patch):
        #     for ypoint in range(patch, image_size+patch-patch, stride+patch):
                ROI = pred_graph[:, :, xpoint:xpoint+crop_size, ypoint:ypoint+crop_size]
                # print(ROI.shape)
                # ROI = ROI.squeeze().permute(2, 1, 0).numpy()
                # print(ROI.shape)
                # print(ROI)
                # cv.imwrite("ROI.png", ROI)
                with torch.no_grad():
                    _, _, pred_edges = model(ROI)
                    pred_edges = (pred_edges > threshold).float().squeeze(0).numpy()
                x_patch_index = -1
                y_patch_index = -1
                for crop_xpoint in range(0, crop_size, patch):
                    x_patch_index += 1
                    for crop_ypoint in range(0, crop_size, patch):
                        y_patch_index += 1
                        y_patch_index = int(y_patch_index % (crop_size / patch))
                        points_patch = patch2point_image[xpoint+crop_xpoint:xpoint+ \
                            crop_xpoint+patch, ypoint+crop_ypoint:ypoint+crop_ypoint+patch]
                        exist_origin_points = np.where(points_patch == 255)
                        if exist_origin_points[0].size != 0:
                            # print(exist_origin_points[0][0], exist_origin_points[1][0])
                            x_origin = exist_origin_points[0][0] + xpoint + crop_xpoint
                            # x_origin = x_origin[0]
                            y_origin = exist_origin_points[1][0] + ypoint + crop_ypoint
                            # y_origin = y_origin[0]

                            # P1
                            conn_p1 = pred_edges[0][x_patch_index][y_patch_index]
                            p1_patch = patch2point_image[xpoint+crop_xpoint-patch:xpoint+crop_xpoint, \
                                ypoint+crop_ypoint-patch:ypoint+crop_ypoint]
                            p1_point = np.where(p1_patch == 255)
                            # print(p1_point[0].size)
                            # print('$'*10)
                            # print(p1_point)
                            # if p1_point[0].size == 0:
                            #     print(1)
                            # print('$' * 10)
                            # print(conn_p1)
                            if (p1_point[0].size != 0) and (conn_p1 == 1):
                                x_target = p1_point[0][0] + xpoint - patch + crop_xpoint
                                # x_target = x_target[0]
                                y_target = p1_point[1][0] + ypoint - patch + crop_ypoint
                                # y_target = y_target[0]
                                origin_point = [y_origin - patch, x_origin - patch]
                                target_point = [y_target - patch, x_target - patch]
                                cv.line(map, origin_point, target_point,
                                        color=(37, 193, 255), thickness=3)
                                # cv.circle(map, origin_point, 1, (0, 255, 255), 2)
                                # cv.circle(map, target_point, 1, (0, 255, 255), 2)
                                cv.line(map, origin_point, origin_point,
                                        color=(0, 255, 255), thickness=1)
                                cv.line(map, target_point, target_point,
                                        color=(0, 255, 255), thickness=1)
                                # cv.imwrite("p1.png", seg_graph)
                            # P2
                            conn_p2 = pred_edges[1][x_patch_index][y_patch_index]
                            p2_patch = patch2point_image[xpoint+crop_xpoint-patch:xpoint+crop_xpoint,
                                       ypoint+crop_ypoint:ypoint+crop_ypoint+patch]
                            p2_point = np.where(p2_patch == 255)
                            if (p2_point[0].size != 0) and (conn_p2 == 1):
                                x_target = p2_point[0][0] + xpoint - patch + crop_xpoint
                                # x_target = x_target[0]
                                y_target = p2_point[1][0] + ypoint + crop_ypoint
                                # y_target = y_target[0]
                                origin_point = [y_origin - patch, x_origin - patch]
                                target_point = [y_target - patch, x_target - patch]
                                cv.line(map, origin_point, target_point,
                                        color=(37, 193, 255), thickness=3)
                                # cv.circle(map, origin_point, 1, (0, 255, 255), 2)
                                # cv.circle(map, target_point, 1, (0, 255, 255), 2)
                                cv.line(map, origin_point, origin_point,
                                        color=(0, 255, 255), thickness=1)
                                cv.line(map, target_point, target_point,
                                        color=(0, 255, 255), thickness=1)
                                # cv.imwrite("P1-2.png", seg_graph)
                            # P3
                            conn_p3 = pred_edges[2][x_patch_index][y_patch_index]
                            p3_patch = patch2point_image[xpoint+crop_xpoint-patch:xpoint+crop_xpoint,
                                       ypoint+crop_ypoint+patch:ypoint+crop_ypoint+patch+patch]
                            p3_point = np.where(p3_patch == 255)
                            if (p3_point[0].size != 0) and (conn_p3 == 1):
                                x_target = p3_point[0][0] + xpoint - patch + crop_xpoint
                                # x_target = x_target[0]
                                y_target = p3_point[1][0] + ypoint + patch + crop_ypoint
                                # y_target = y_target[0]
                                origin_point = [y_origin - patch, x_origin - patch]
                                target_point = [y_target - patch, x_target - patch]
                                cv.line(map, origin_point, target_point,
                                        color=(37, 193, 255), thickness=3)
                                # cv.circle(map, origin_point, 1, (0, 255, 255), 2)
                                # cv.circle(map, target_point, 1, (0, 255, 255), 2)
                                cv.line(map, origin_point, origin_point,
                                        color=(0, 255, 255), thickness=1)
                                cv.line(map, target_point, target_point,
                                        color=(0, 255, 255), thickness=1)
                            # P4
                            conn_p4 = pred_edges[3][x_patch_index][y_patch_index]
                            p4_patch = patch2point_image[xpoint+crop_xpoint:xpoint+crop_xpoint+patch,
                                       ypoint+crop_ypoint+patch:ypoint+crop_ypoint+patch+patch]
                            p4_point = np.where(p4_patch == 255)
                            if (p4_point[0].size != 0) and (conn_p4 == 1):
                                x_target = p4_point[0][0] + xpoint + crop_xpoint
                                # x_target = x_target[0]
                                y_target = p4_point[1][0] + ypoint + patch + crop_ypoint
                                # y_target = y_target[0]
                                origin_point = [y_origin - patch, x_origin - patch]
                                target_point = [y_target - patch, x_target - patch]
                                cv.line(map, origin_point, target_point,
                                        color=(37, 193, 255), thickness=3)
                                # cv.circle(map, origin_point, 1, (0, 255, 255), 2)
                                # cv.circle(map, target_point, 1, (0, 255, 255), 2)
                                cv.line(map, origin_point, origin_point,
                                        color=(0, 255, 255), thickness=1)
                                cv.line(map, target_point, target_point,
                                        color=(0, 255, 255), thickness=1)
                            # P5
                            conn_p5 = pred_edges[4][x_patch_index][y_patch_index]
                            p5_patch = patch2point_image[xpoint+crop_xpoint+patch:xpoint+crop_xpoint+ \
                                    patch+patch,ypoint+crop_ypoint+patch:ypoint+crop_ypoint+patch+patch]
                            p5_point = np.where(p5_patch == 255)
                            if (p5_point[0].size != 0) and (conn_p5 == 1):
                                x_target = p5_point[0][0] + xpoint + patch + crop_xpoint
                                # x_target = x_target[0]
                                y_target = p5_point[1][0] + ypoint + patch + crop_ypoint
                                # y_target = y_target[0]
                                origin_point = [y_origin - patch, x_origin - patch]
                                target_point = [y_target - patch, x_target - patch]
                                cv.line(map, origin_point, target_point,
                                        color=(37, 193, 255), thickness=3)
                                # cv.circle(map, origin_point, 1, (0, 255, 255), 2)
                                # cv.circle(map, target_point, 1, (0, 255, 255), 2)
                                cv.line(map, origin_point, origin_point,
                                        color=(0, 255, 255), thickness=1)
                                cv.line(map, target_point, target_point,
                                        color=(0, 255, 255), thickness=1)
                            # P6
                            conn_p6 = pred_edges[5][x_patch_index][y_patch_index]
                            p6_patch = patch2point_image[xpoint+crop_xpoint+patch:xpoint+crop_xpoint+patch+patch,
                                       ypoint+crop_ypoint:ypoint+crop_ypoint+patch]
                            p6_point = np.where(p6_patch == 255)
                            if (p6_point[0].size != 0) and (conn_p6 == 1):
                                x_target = p6_point[0][0] + xpoint + patch + crop_xpoint
                                # x_target = x_target[0]
                                y_target = p6_point[1][0] + ypoint + crop_ypoint
                                # y_target = y_target[0]
                                origin_point = [y_origin - patch, x_origin - patch]
                                target_point = [y_target - patch, x_target - patch]
                                cv.line(map, origin_point, target_point,
                                        color=(37, 193, 255), thickness=3)
                                # cv.circle(map, origin_point, 1, (0, 255, 255), 2)
                                # cv.circle(map, target_point, 1, (0, 255, 255), 2)
                                cv.line(map, origin_point, origin_point,
                                        color=(0, 255, 255), thickness=1)
                                cv.line(map, target_point, target_point,
                                        color=(0, 255, 255), thickness=1)
                            # P7
                            conn_p7 = pred_edges[6][x_patch_index][y_patch_index]
                            p7_patch = patch2point_image[xpoint+crop_xpoint+patch:xpoint+crop_xpoint+patch+patch,
                                       ypoint+crop_ypoint-patch:ypoint+crop_ypoint]
                            p7_point = np.where(p7_patch == 255)
                            if (p7_point[0].size != 0) and (conn_p7 == 1):
                                x_target = p7_point[0][0] + xpoint + patch + crop_xpoint
                                # x_target = x_target[0]
                                y_target = p7_point[1][0] + ypoint - patch + crop_ypoint
                                # y_target = y_target[0]
                                origin_point = [y_origin - patch, x_origin - patch]
                                target_point = [y_target - patch, x_target - patch]
                                cv.line(map, origin_point, target_point,
                                        color=(37, 193, 255), thickness=3)
                                # cv.circle(map, origin_point, 1, (0, 255, 255), 2)
                                # cv.circle(map, target_point, 1, (0, 255, 255), 2)
                                cv.line(map, origin_point, origin_point,
                                        color=(0, 255, 255), thickness=1)
                                cv.line(map, target_point, target_point,
                                        color=(0, 255, 255), thickness=1)
                            # P8
                            conn_p8 = pred_edges[7][x_patch_index][y_patch_index]
                            p8_patch = patch2point_image[xpoint+crop_xpoint:xpoint+crop_xpoint+patch,
                                       ypoint+crop_ypoint-patch:ypoint+crop_ypoint]
                            p8_point = np.where(p8_patch == 255)
                            if (p8_point[0].size != 0) and (conn_p8 == 1):
                                x_target = p8_point[0][0] + xpoint + crop_xpoint
                                # x_target = x_target[0]
                                y_target = p8_point[1][0] + ypoint - patch + crop_ypoint
                                # y_target = y_target[0]
                                origin_point = [y_origin - patch, x_origin - patch]
                                target_point = [y_target - patch, x_target - patch]
                                cv.line(map, origin_point, target_point,
                                        color=(37, 193, 255), thickness=3)
                                # cv.circle(map, origin_point, 1, (0, 255, 255), 2)
                                # cv.circle(map, target_point, 1, (0, 255, 255), 2)
                                cv.line(map, origin_point, origin_point,
                                        color=(0, 255, 255), thickness=1)
                                cv.line(map, target_point, target_point,
                                        color=(0, 255, 255), thickness=1)
        cv.imwrite("../results/final_pred_2048_draw/" + image_name, map)

if __name__ == '__main__':
    image_path = "E:/Code/RoadGraph-zxh/results/images_2048/"
    image_size = 2048
    crop_size = 512
    stride = 512
    patch = 16
    model = UNet(3, 1,False)
    # model = DinkNet34()
    threshold = 0.1
    generate_graph(image_path, image_size, crop_size, stride, patch, model, threshold)