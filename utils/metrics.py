import warnings
from torch import nn
import cv2
import numpy as np
import torch
warnings.simplefilter("ignore", (UserWarning, FutureWarning, RuntimeWarning))
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score

class BCEDiceLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super().__init__()

    def forward(self, input, target):
        pred = input.view(-1)
        truth = target.view(-1)
        # truth = cv2.cvtColor(truth, cv2.COLOR_BGR2GRAY)

        # BCE loss
        # print(pred.shape)
        # print(truth.shape)
        # bce_loss = nn.BCELoss()(pred, truth).double()
        #
        # # Dice Loss
        # dice_coef = (2.0 * (pred * truth).double().sum() + 1) / (
        #     pred.double().sum() + truth.double().sum() + 1
        # )
        bce_loss = nn.BCELoss()(pred.to(torch.float32), truth.to(torch.float32))

        # Dice Loss
        dice_coef = (2.0 * (pred * truth).sum() + 1) / (
            pred.sum() + truth.sum() + 1
        )
        #
        # return bce_loss + (1 - dice_coef)
        return bce_loss

class BCEDiceLoss_f1(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super().__init__()

    def forward(self, input, target):
        # print(input.shape)
        pred = input.view(-1)
        truth = target.view(-1)
        # truth = cv2.cvtColor(truth, cv2.COLOR_BGR2GRAY)

        # BCE loss
        # print(pred.shape)
        # print(truth.shape)
        # bce_loss = nn.BCELoss()(pred, truth).double()
        #
        # # Dice Loss
        # dice_coef = (2.0 * (pred * truth).double().sum() + 1) / (
        #     pred.double().sum() + truth.double().sum() + 1
        # )

        bce_loss = nn.BCELoss()(pred.to(torch.float32), truth.to(torch.float32))

        # Dice Loss
        dice_coef = (2.0 * (pred * truth).sum() + 1) / (
            pred.sum() + truth.sum() + 1
        )
        #
        return bce_loss + (1 - dice_coef)


# https://github.com/pytorch/examples/blob/master/imagenet/main.py
class MetricTracker(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# https://stackoverflow.com/questions/48260415/pytorch-how-to-compute-iou-jaccard-index-for-semantic-segmentation
def jaccard_index(input, target):

    intersection = (input * target).long().sum()
    union = (
        input.long().sum()
        + target.long().sum()
        - intersection
    )

    if union == 0:
        return float("nan")
    else:
        return float(intersection) / float(max(union, 1))


# https://github.com/pytorch/pytorch/issues/1249
def dice_coeff(input, target):
    num_in_target = input.size(0)

    smooth = 1.0
    # print(input.size)
    # print(target.shape)

    pred = input.view(num_in_target, -1)
    truth = target.view(num_in_target, -1)

    intersection = (pred * truth).sum(1)

    loss = (2.0 * intersection + smooth) / (pred.sum(1) + truth.sum(1) + smooth)
    return loss.mean().item()

def f1(input, target):
    num_in_target = input.size(0)
    # smooth = 1.
    pred = input.view(num_in_target, -1)
    truth = target.view(num_in_target, -1)
    pred = pred.cpu().detach().numpy().tolist()
    truth = truth.cpu().detach().numpy().tolist()
    pred, truth = np.array(pred).flatten(), np.array(truth).flatten()
    # train_sampling_labels_crop = np.logical_and(target == classes, input == classes)
    # union = np.logical_or(target == classes, input == classes)

    f1 = f1_score(y_true=truth, y_pred=pred)
    # recall = recall_score(y_true=truth, y_pred=pred, pos_label=1)
    # acc = precision_score(y_true=truth, y_pred=pred, pos_label=1)
    # iou = np.sum(train_sampling_labels_crop) / np.sum(union)

    return f1

def recall(input, target):
    num_in_target = input.size(0)
    # smooth = 1.
    pred = input.view(num_in_target, -1)
    truth = target.view(num_in_target, -1)
    pred = pred.cpu().detach().numpy().tolist()
    truth = truth.cpu().detach().numpy().tolist()
    pred, truth = np.array(pred).flatten(), np.array(truth).flatten()
    # train_sampling_labels_crop = np.logical_and(target == classes, input == classes)
    # union = np.logical_or(target == classes, input == classes)

    # f1 = f1_score(y_true=truth, y_pred=pred, pos_label=1)
    recall = recall_score(y_true=truth, y_pred=pred)
    # acc = precision_score(y_true=truth, y_pred=pred, pos_label=1)
    # iou = np.sum(train_sampling_labels_crop) / np.sum(union)

    return recall

def precision(input, target):
    num_in_target = input.size(0)
    smooth = 1e-5
    pred = input.view(num_in_target, -1)
    truth = target.view(num_in_target, -1)
    pred = pred.cpu().detach().numpy().tolist()
    truth = truth.cpu().detach().numpy().tolist()
    pred, truth = np.array(pred).flatten(), np.array(truth).flatten()
    # train_sampling_labels_crop = np.logical_and(target == classes, input == classes)
    # union = np.logical_or(target == classes, input == classes)

    # f1 = f1_score(y_true=truth, y_pred=pred, pos_label=1)
    # recall = recall_score(y_true=truth, y_pred=pred, pos_label=1)
    precision = precision_score(y_true=truth, y_pred=pred)
    # iou = np.sum(train_sampling_labels_crop) / np.sum(union)

    return precision

def accuracy(input, target):
    num_in_target = input.size(0)
    smooth = 1e-5
    pred = input.view(num_in_target, -1)
    truth = target.view(num_in_target, -1)
    pred = pred.cpu().detach().numpy().tolist()
    truth = truth.cpu().detach().numpy().tolist()
    # pred, truth = np.array(pred).flatten(), np.array(truth).flatten()
    # train_sampling_labels_crop = np.logical_and(target == classes, input == classes)
    # union = np.logical_or(target == classes, input == classes)

    # f1 = f1_score(y_true=truth, y_pred=pred, pos_label=1)
    # recall = recall_score(y_true=truth, y_pred=pred, pos_label=1)
    accuracy = accuracy_score(y_true=truth, y_pred=pred)
    # iou = np.sum(train_sampling_labels_crop) / np.sum(union)

    return accuracy

def iou(input, target, classes=1):
    num_in_target = input.size(0)
    smooth = 1e-5
    pred = input.view(num_in_target, -1)
    truth = target.view(num_in_target, -1)
    pred = pred.cpu().detach().numpy().tolist()
    truth = truth.cpu().detach().numpy().tolist()
    # pred, truth = np.array(pred).flatten(), np.array(truth).flatten()
    intersection = np.logical_and(truth == classes, pred == classes)
    union = np.logical_or(truth == classes, pred == classes)

    # f1 = f1_score(y_true=truth, y_pred=pred, pos_label=1)
    # recall = recall_score(y_true=truth, y_pred=pred, pos_label=1)
    # acc = precision_score(y_true=truth, y_pred=pred, pos_label=1)
    iou = (np.sum(intersection)+smooth) / (np.sum(union)+smooth)

    return iou




