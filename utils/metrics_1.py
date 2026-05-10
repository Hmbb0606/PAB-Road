from torch import nn
import cv2

class BCEDiceLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super().__init__()

    def forward(self, input, target):
        pred = input.view(-1)
        truth = target.view(-1)
        # truth = cv2.cvtColor(truth, cv2.COLOR_BGR2GRAY)

        # BCE loss
        # print(pred.shape)
        # print(truth)
        bce_loss = nn.BCELoss()(pred, truth).double()

        # Dice Loss
        dice_coef = (2.0 * (pred * truth).double().sum() + 1) / (
            pred.double().sum() + truth.double().sum() + 1
        )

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

    intersection = (input * target).long().sum().data.cpu()[0]
    union = (
        input.long().sum().data.cpu()[0]
        + target.long().sum().data.cpu()[0]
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
    # print('input', input.shape) -> (1,1,512,512)
    # print('target', target.shape) -> (1,1,512,512)
    pred = input.view(num_in_target, -1)
    truth = target.view(num_in_target, -1)
    # print('pred', pred.shape) -> (1, 512*512)=(1,262144)
    # print('truth', truth.shape) -> (1, 512*512)=(1,262144)
    # print('pred', pred) -> value:0~1
    # print('truth', truth) -> value:0/1
    intersection = (pred * truth).sum(1)
    # print((pred*truth).shape)
    # print(train_sampling_labels_crop)
    loss = (2.0 * intersection + smooth) / (pred.sum(1) + truth.sum(1) + smooth)
    return loss.mean().item()

def accuracy(input, target):
    num_in_target = input.size(0)

    smooth = 1.0
    pred = input.view(num_in_target, -1)
    truth = target.view(num_in_target, -1)
    # print(pred.shape)
    # print(truth.shape)

    truth = (truth >= 0.5).float()
    pred = pred.squeeze().cpu().detach().numpy()
    truth = truth.squeeze().cpu().detach().numpy()
    print(pred)
    # print(truth)
    TP, TN, FP, FN = 0, 0, 0, 0
    for pixel in range(len(truth)):
        if int(pred[pixel]) == 1 & int(truth[pixel]) == 1:
            TP += 1
        elif int(pred[pixel]) == 0 & int(truth[pixel]) == 1:
            FP += 1
        else:
            continue
    # print(TP)
    # print(FP)
    return (TP+smooth)/(TP+FP+smooth)