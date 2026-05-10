import numpy as np  # 数据结构
import sklearn.cluster as skc  # 密度聚类
from sklearn import metrics   # 评估模型
import matplotlib.pyplot as plt  # 可视化绘图
from PIL import Image
import cv2 as cv


def Clustering(image, eps, min_samples):
    # image = np.array(Image.open(f'666.png'))
    # image = cv.imread("666.png")
    # image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    # 遍历图像找出所有道路点（像素值为255的点），找到就把坐标添加到road_points里
    road_points = []
    for x in range(len(image[0])):
        for y in range(len(image[1])):
            if image[x][y] == 255:
                road_points.append([x, y])

    # 检查是否有任何道路点
    if len(road_points) == 0:
        print("No road points detected in the image. Returning an empty result.")
        # 如果没有点，返回一张空白图片（与原图大小一致）
        return np.zeros_like(image, dtype=np.uint8)
    # 注释掉的代码是一个计算道路节点的算法（使用距离阈值）
    # road_nodes = []
    # for i in range(len(road_points)):
    #     for j in range(i+1):
    #         if (road_points[i][0] - road_points[j][0]) ** 2 + (road_points[i][1] - road_points[j][1]) ** 2 >= 0 \
    #                 and (road_points[i][0] - road_points[j][0]) ** 2 + (road_points[i][1] - road_points[j][1]) ** 2 <= 15.8:
    #             xnode = int((road_points[i][0] + road_points[j][0])/2)
    #             ynode = int((road_points[i][1] + road_points[j][1])/2)
    #             road_nodes.append([xnode, ynode])

    # 将点道路点坐标转化为numpy数组
    X = np.array(road_points)

    # db = skc.DBSCAN(eps=1, min_samples=1).fit(X) # no patch loss
    # 使用DBSCAN算法进行聚类
    db = skc.DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    # 获取聚类标签，-1表示噪声点
    labels = db.labels_  #和X同一个维度，labels对应索引序号的值 为她所在簇的序号。若簇编号为-1，表示为噪声

    # print('每个样本的簇标号:')
    # print(labels)

    # 计算噪声点比例
    # raito = len(labels[labels[:] == -1]) / len(labels)  #计算噪声点个数占总数的比例
    # print('噪声比:', format(raito, '.2%'))

    # 计算聚类数量（不包括噪声）
    n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)  # 获取分簇的数目

    # print('分簇的数目: %d' % n_clusters_)
    # print("轮廓系数: %0.3f" % metrics.silhouette_score(X, labels)) #轮廓系数评价聚类的好坏

    # for i in range(n_clusters_):
    #     print('簇 ', i, '的所有样本:')
    #     one_cluster = X[labels == i]
    #     print(one_cluster)
    #     plt.plot(one_cluster[:,0],one_cluster[:,1],'o', ms=1)

    # init_img = np.zeros([2048+128*2, 2048+128*2])
    # init_img = np.zeros([2048, 2048])
    # init_img = np.zeros([512, 512])

    # 结果的可视化
    init_img = np.zeros([2048+8, 2048+8])

    # 遍历每个聚类
    for i in range(n_clusters_):
        # print('簇 ', i, '的所有样本:')
        # 获取当前聚类的所有点
        one_cluster = X[labels == i]
        # print(one_cluster)
        # 计算聚类中心点
        point = tuple(map(int, (np.mean(one_cluster, 0))))
        # print(point[0])
        # 交换x,y坐标（因为OpenCV的坐标系和numpy的不同）
        point = list(point)
        # print(point)
        # list(point)[0], list(point)[1] = list(point)[1], list(point)[0]
        point[0], point[1] =  point[1], point[0]
        # print(point)
        # print(x)
        point = tuple(point)
        # y = np.mean(one_cluster[:, 1])
        # print(np.mean(one_cluster[:, 0]), np.mean(one_cluster[:, 1]))

        # plt.plot(np.mean((one_cluster[:,0])), np.mean(one_cluster[:,1]),'o', ms=1)
        # 在图像上画点
        cv.rectangle(init_img, point, point, (255, 255, 255), thickness=1, lineType=4)

    # plt.show()
    # cv.imwrite("777.png", init_img)
    return init_img

if __name__ == '__main__':
    pred_points = cv.imread("region_8_sat_0.png")
    img = cv.cvtColor(pred_points, cv.COLOR_BGR2GRAY)
    Clustering(img)