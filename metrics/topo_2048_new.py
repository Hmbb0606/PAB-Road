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

    '''
    image_path: E:/Code/RoadGraph-zxh/results/images_2048/
    image: 文件名
    patch：超参数 patch块的大小
    '''

    # 文件名
    image_name = image

    # 预测lines的地址
    pred_lines = (image_path + image).replace("images_2048", "lines_2048")

    # 预测points的地址
    pred_points = (image_path + image).replace("images_2048", "points_2048")

    # 预测edges的地址
    pred_edges = (image_path + image).replace("images_2048", "edges_2048")
    pred_edges = pred_edges.replace(".png", "")

    # map
    # 读取原图 E:/Code/RoadGraph-zxh/results/images_2048/region_108_sat.png
    map = cv.imread(image_path + image)
    map = transforms.functional.to_tensor(map).unsqueeze(0) # 转换为torch张量
    map = F.pad(map, [patch, patch, patch, patch]) # 添加padding

    # pred lines
    # 读取预测的线图
    pred_lines = cv.imread(pred_lines)
    pred_lines = cv.cvtColor(pred_lines, cv.COLOR_BGR2GRAY)

    # pred points
    # 读取预测的点图
    pred_points = cv.imread(pred_points)
    pred_points = cv.cvtColor(pred_points, cv.COLOR_BGR2GRAY)

    # pred_edges
    # 读取预测的边图
    pred_edges = scio.loadmat(pred_edges)['edge_data']

    # 对预测的点进行DBSCAN聚类
    # DBSCAN算法的两个关键参数：
    # eps：邻域半径，决定了点之间被认为是邻居的最大距离
    # min_samples：形成核心点所需的最小邻居数
    pred_points = Clustering(pred_points, eps=1, min_samples=5)
    cv.imwrite("point_cluster_output.png", pred_points)
    # patch2point_image = np.zeros([2048+padding*2, 2048+padding*2])
    # 创建空白图像存储点
    patch2point_image = np.zeros([2048+patch, 2048+patch])
    absolute_indices_points = []
    # 遍历图像patch
    point_index = 0
    line_index = 0
    for xpoint in range(patch, len(pred_lines[0]), patch):
        for ypoint in range(patch, len(pred_lines[1]), patch):
            # 提取当前patch的线和点的patch块
            img_lines_patch = pred_lines[xpoint:xpoint + patch, ypoint:ypoint + patch]
            img_points_patch = pred_points[xpoint:xpoint + patch, ypoint:ypoint + patch]
            # 找出当前patch的线和点的patch块中的道路像素并存放到列表中
            road_lines = np.where(img_lines_patch == 255)
            road_points = np.where(img_points_patch == 255)

            # 处理点的位置
            # 如果这个patch块内有道路点像素
            if road_points[0].size != 0:
                # 之前的处理方式是，计算所有道路点的平均位置，再加上偏移量
                # 旧方法：计算patch中所有道路点的平均位置
                # 新方法：直接使用第一个道路点的位置
                    # 性能考虑：直接使用第一个点比计算平均值更快
                    # 准确性：在某些情况下，使用第一个检测到的点可能比使用平均位置更准确
                    # 简化处理：避免了浮点数平均值的取整操作
                # x_mean = np.int32(np.mean(road_points[0])) + xpoint
                # y_mean = np.int32(np.mean(road_points[1])) + ypoint
                x_mean = road_points[0][0] + xpoint # road_points[0] 存储x坐标
                y_mean = road_points[1][0] + ypoint # road_points[1] 存储y坐标
                absolute_indices = (y_mean, x_mean) # 注意这里x y坐标交换了顺序
                absolute_indices_points.append(absolute_indices) # 将坐标添加到结果列表中
                point_index = point_index + 1

            # 如果这个patch块内没有道路点像素
            else:
                # 如果道路线这个patch快内有点
                if road_lines[0].size != 0:
                    # print(len(road_points[0]))
                    # relative_indices = np.where(img_patch == 255)
                    # print(relative_indices)
                    # 计算patch中所有道路点的平均位置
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
                    line_index = line_index + 1

    # print('point_index={}, line_index={}'.format(point_index, line_index))
    for point in absolute_indices_points:
        # 当左上角和右下角坐标相同时，cv.rectangle实际上画的是一个点
        # 使用int()确保坐标是整数，因为OpenCV不接受浮点数坐标
        cv.rectangle(patch2point_image, (int(point[0]), int(point[1])), (int(point[0]), int(point[1])), (255, 255, 255),
                     thickness=1, lineType=4)
    # print('*'*60)
    cv.imwrite("point+line_output.png", patch2point_image)

    # 返回原图（map），文件路径（image_2048），预测的点图（patch2point_image），预测的边图（pred_edges）
    return map, image_name, patch2point_image, pred_edges

'''
    image_size = 2048
    crop_size = 512
    stride = 512
    patch = 4
'''
def generate_graph(image_path, image_size, crop_size, stride, patch, model, threshold):
    for image in tqdm(os.listdir(image_path)):
        pred_graph = np.zeros([image_size, image_size])
        map, image_name, patch2point_image, pred_edges = RoadNet(image_path, image, patch)
        # print('*'*50)
        # print(image_name)
        # print('*'*50)
        # patch2point_image = torch.from_numpy(patch2point_image)
        # patch2point_image = F.pad(patch2point_image, [patch, patch, patch, patch])
        #  F1 = 76.20
        for xpoint in range(patch, image_size+patch, stride):
            for ypoint in range(patch, image_size+patch, stride):
        # for xpoint in range(patch, image_size+patch-patch, stride+patch):
        #     for ypoint in range(patch, image_size+patch-patch, stride+patch):
                ROI = map[:, :, xpoint:xpoint+crop_size, ypoint:ypoint+crop_size]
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

                            if (p1_point[0].size != 0) and (conn_p1 == 1):
                                x_target = p1_point[0][0] + xpoint - patch + crop_xpoint
                                # x_target = x_target[0]
                                y_target = p1_point[1][0] + ypoint - patch + crop_ypoint
                                # y_target = y_target[0]
                                origin_point = [y_origin - patch, x_origin - patch]
                                target_point = [y_target - patch, x_target - patch]
                                cv.line(pred_graph, origin_point, target_point,
                                        color=(255, 255, 255), thickness=1)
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
                                cv.line(pred_graph, origin_point, target_point
                                        , color=(255, 255, 255), thickness=1)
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
                                cv.line(pred_graph, origin_point, target_point
                                        , color=(255, 255, 255), thickness=1)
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
                                cv.line(pred_graph, origin_point, target_point
                                        , color=(255, 255, 255), thickness=1)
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
                                cv.line(pred_graph, origin_point, target_point
                                        , color=(255, 255, 255), thickness=1)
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
                                cv.line(pred_graph, origin_point, target_point
                                        , color=(255, 255, 255), thickness=1)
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
                                cv.line(pred_graph, origin_point, target_point
                                        , color=(255, 255, 255), thickness=1)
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
                                cv.line(pred_graph, origin_point, target_point
                                        , color=(255, 255, 255), thickness=1)
        cv.imwrite("../results/final_pred_2048/" + image_name, pred_graph)

if __name__ == '__main__':

    image_path = "/home/wenhai-li/Code/PAB-Road/results/images_2048/"
    image_size = 2048
    crop_size = 512
    stride = 512
    patch = 4
    model = UNet(3, 1)
    # model = DinkNet34()
    threshold = 0.1
    generate_graph(image_path, image_size, crop_size, stride, patch, model, threshold)

