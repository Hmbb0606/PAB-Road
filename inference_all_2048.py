import numpy as np
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from utils.hparams import HParam
import argparse
import torch
import torch.nn as nn
import cv2
import os
import scipy.io as scio
from datasets import dataloader_2048
from torchvision import transforms
from torch.utils.data import DataLoader
from utils import metrics
import torch.nn.functional as F
from models.dinknet import DinkNet34, DinkNet34_all
from models.UNet import UNet
from models.RoadGraph import RoadGraph
from models.ResNet import ResNet18

def test(test_loader, model, pred_lines_dir, pred_points_dir, pred_edges_dir):
    model.eval()
    if not os.path.exists(pred_lines_dir):
        os.makedirs(pred_lines_dir)
    if not os.path.exists(pred_points_dir):
        os.makedirs(pred_points_dir)

    TN_lines, TP_lines, FN_lines, FP_lines = 0., 0., 0., 0.
    TN_points, TP_points, FN_points, FP_points = 0., 0., 0., 0.
    for idx, data in enumerate(tqdm(test_loader, desc="testing")):
        # get the inputs and wrap in Variable
        inputs = data["image"].cuda()
        #  >>>>>>>>>>>>>>>
        #  >>>>>>>>>>>>>>>  inputs = [2048+8, 2048+8] @@@@@@@@@@@@@@@@
        #  >>>>>>>>>>>>>>>
        inputs = F.pad(inputs, [args.patch, args.patch, args.patch, args.patch])
        labels = data["mask"].cuda()
        labels = F.pad(labels, [args.patch, args.patch, args.patch, args.patch])
        labels_points = data["mask_points"].cuda()
        # label_key_points = data["mask_key_points"].cuda()
        edge_labels = data["edge"].cuda()
        # point_labels = data["point"].cuda()

        # pred_lines = np.zeros([args.image_size, args.image_size])
        # pred_lines = torch.from_numpy(pred_lines)
        # pred_lines = F.pad(pred_lines, [args.patch, args.patch, args.patch, args.patch])
        #
        # pred_points = np.zeros([args.image_size, args.image_size])
        # pred_points = torch.from_numpy(pred_points)
        # pred_points = F.pad(pred_points, [args.patch, args.patch, args.patch, args.patch])

        pred_lines = torch.zeros([args.image_size + 2*args.patch, args.image_size + 2*args.patch])
        # print(labels.shape)
        # print(pred_lines.shape)
        pred_points = torch.zeros([args.image_size + 2*args.patch, args.image_size + 2*args.patch])
        pred_edges = np.zeros([8, int(args.image_size/args.patch),
                               int(args.image_size/args.patch)])

        image_name = data["name"][0]
        # image_name = 'regi' + image_name
        img_name = image_name[:-4]
        for i in range(int(args.image_size / args.crop_size)):
            for j in range(int(args.image_size / args.crop_size)):
                crop_image = inputs[:,:,i*args.crop_size:(i+1)*args.crop_size,\
                      j*args.crop_size:(j+1)*args.crop_size]
                with torch.no_grad():
                    lines, points, edges = model(crop_image)
                    edges = (edges > 0.5).float()
                    pred_lines[i*args.crop_size:(i+1)*args.crop_size,\
                          j*args.crop_size:(j+1)*args.crop_size] = lines
                    pred_points[i*args.crop_size:(i+1)*args.crop_size,\
                          j*args.crop_size:(j+1)*args.crop_size] = points
                    edges = edges.cpu().squeeze().detach().numpy()
                    pred_edges[:, i*int(args.crop_size/args.patch):(i+1)*int(args.crop_size/ \
                        args.patch), j*int(args.crop_size/args.patch):(j+1)*int(args.crop_size/ \
                        args.patch)]= edges
        scio.savemat("./results/edges_2048/"+img_name+".mat", {'edge_data': pred_edges})

        outputs_lines = (pred_lines > 0.5).float()
        outputs_points = (pred_points > 0.5).float()
        pred_lines = outputs_lines.squeeze().clone().detach().cpu().numpy()
        pred_points = outputs_points.squeeze().clone().detach().cpu().numpy()

        pred_lines[pred_lines == 1] = 255
        # pred_lines[pred_lines == 0] = 0
        pred_points[pred_points == 1] = 255
        # pred_points[pred_points == 0] = 0
        # print(pred.shape)
        # pred = cv2.resize(pred, (origin_shape[1], origin_shape[0]), interpolation=cv2.INTER_NEAREST)

        cv2.imwrite(os.path.join(pred_lines_dir, image_name), pred_lines)
        cv2.imwrite(os.path.join(pred_points_dir, image_name), pred_points)

        # outputs = model(inputs)
        # loss = criterion(outputs, labels)

        matrix_lines = confusion_matrix(outputs_lines.cpu().detach().numpy().flatten(), labels.cpu().detach().numpy().flatten(),
                                  labels=[0, 1])
        TP_lines += matrix_lines[1][1]
        TN_lines += matrix_lines[0][0]
        FN_lines += matrix_lines[1][0]
        FP_lines += matrix_lines[0][1]

        matrix_points = confusion_matrix(outputs_points.cpu().detach().numpy().flatten(), labels.cpu().detach().numpy().flatten(),
                                  labels=[0, 1])
        TP_points += matrix_points[1][1]
        TN_points += matrix_points[0][0]
        FN_points += matrix_points[1][0]
        FP_points += matrix_points[0][1]

    Acc_lines = (TP_lines + TN_lines) / (TP_lines + TN_lines + FP_lines + FN_lines)
    pre_lines = TP_lines / (TP_lines + FP_lines)
    rec_lines = TP_lines / (TP_lines + FN_lines)
    IoU_lines = TP_lines / (TP_lines + FN_lines + FP_lines)
    F1_lines = (2 * pre_lines * rec_lines) / (pre_lines + rec_lines)

    Acc_points = (TP_points + TN_points) / (TP_points + TN_points + FP_points + FN_points)
    pre_points= TP_points / (TP_points + FP_points)
    rec_points = TP_points / (TP_points + FN_points)
    IoU_points = TP_points / (TP_points + FN_points + FP_points)
    F1_points= (2 * pre_points * rec_points) / (pre_points + rec_points)

    print(("lines_metrics"))
    print("acc: {:.4f} pre: {:.4f} rec: {:.4f} IoU: {:.4f} F1: {:.4f}".format(Acc_lines, pre_lines, rec_lines, IoU_lines, F1_lines))
    print("points_metrics")
    print("acc: {:.4f} pre: {:.4f} rec: {:.4f} IoU: {:.4f} F1: {:.4f}".format(Acc_points, pre_points, rec_points, IoU_points, F1_points))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Road and Building Extraction")
    parser.add_argument(
        "-c", "--config", type=str, required=True, help="yaml file for configuration"
    )
    parser.add_argument(
        "--epochs",
        default=20,
        type=int,
        metavar="N",
        help="number of total epochs to run",
    )
    parser.add_argument(
        "--resume",
        default="",
        type=str,
        metavar="PATH",
        help="path to latest checkpoint (default: none)",
    )
    parser.add_argument("--name", default="default", type=str, help="Experiment name")
    parser.add_argument("--image_size", default=2048, type=int, help="map size")
    parser.add_argument("--crop_size", default=512, type=int, help="crop image size")
    parser.add_argument("--patch", default=4, type=int, help="patch size")

    args = parser.parse_args()
    hp = HParam(args.config)

    mass_dataset = dataloader_2048.ImageDataset(
        hp, False, transform=transforms.Compose([dataloader_2048.ToTensorTarget()])
    )

    test_dataloader = DataLoader(
        mass_dataset, batch_size=1, num_workers=0, shuffle=False,
        pin_memory=True
    )

    # model = DinkNet34()
    model = UNet(3, 1)
    # model = RoadGraph(backbone='resnet', output_stride=8)
    # model = ResNet18()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    path = './checkpoints/best-79.29.pth'
    ckpt = torch.load(path)
    model.load_state_dict(ckpt['state_dict'], strict=False)
    # criterion = metrics.BCEDiceLoss()

    # pred_lines_dir = "results/lines"
    # pred_points_dir = "results/points"
    # pred_edges_dir = "results/edges"

    pred_lines_dir = "results/lines_2048"
    pred_points_dir = "results/points_2048"
    pred_edges_dir = "results/edges_2048"

    test(test_dataloader, model, pred_lines_dir, pred_points_dir, pred_edges_dir)
