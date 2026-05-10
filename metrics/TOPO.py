import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
from tqdm import tqdm
import os


def calculate_scores(gt_points,pred_points):
    gt_tree = cKDTree(gt_points)
    if len(pred_points):
        pred_tree = cKDTree(pred_points)
    else:
        return 0,0,0
    thr = 3
    dis_gt2pred,_ = pred_tree.query(gt_points, k=1)
    dis_pred2gt,_ = gt_tree.query(pred_points, k=1)
    recall = len([x for x in dis_gt2pred if x<thr])/len(dis_gt2pred)
    acc = len([x for x in dis_pred2gt if x<thr])/len(dis_pred2gt)
    r_f = 0
    if acc*recall:
        r_f = 2*recall * acc / (acc+recall)
    return acc, recall, r_f

def pixel_eval_metric(pred_path):
    def tuple2list(t):
        # print(t)
        return [[t[0][x],t[1][x]] for x in range(len(t[0]))]
    topo = (0, 0, 0)
    for pred_mask in tqdm(os.listdir(pred_path)):
        pred_mask = pred_path + pred_mask
        # print(pred_mask)
        gt_mask = pred_mask.replace("final_pred_2048", "labels_2048")
        gt_mask = gt_mask.replace("sat", "gt")
        # print(gt_mask)
        # print(pred_mask)
        pred_mask = np.array(Image.open(pred_mask))

        gt_mask = np.array(Image.open(gt_mask))
        # import torch
        # import torch.nn.functional as F
        # gt_mask = torch.from_numpy(gt_mask)
        # gt_mask = F.pad(gt_mask, [4, 4, 4, 4]).numpy()
        gt_points = tuple2list(np.where(gt_mask!=0))
        if np.where(gt_mask!=0)[0].size != 0:
            # print(gt_points)
            pred_points = tuple2list(np.where(pred_mask!=0))
            # print(pred_points)
            # topo += tuple(x + y for x, y in zip(topo, calculate_scores(gt_points,pred_points)))

            topo = zip(topo, calculate_scores(gt_points,pred_points))
            topo = tuple(map(sum, topo))
        # topo = tuple(topo)
        # topo += calculate_scores(gt_points,pred_points)
        # print(topo)
        # print(calculate_scores(gt_points,pred_points))
    # print(topo[0]/len(os.listdir(pred_path)), topo[1]/len(os.listdir(pred_path)), topo[2]/len(os.listdir(pred_path)))
    print("Prec: {:.4f} Rec: {:.4f} F1: {:.4f}".format(topo[0]/len(os.listdir(pred_path)),
                                                       topo[1]/len(os.listdir(pred_path)),
                                                       topo[2]/len(os.listdir(pred_path))))


pred_path = '/home/wenhai-li/Code/PAB-Road/results/final_pred_2048/'
pixel_eval_metric(pred_path)

