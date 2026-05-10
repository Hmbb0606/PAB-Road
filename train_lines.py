import warnings
warnings.simplefilter("ignore", (UserWarning, FutureWarning, RuntimeWarning))
from utils.hparams import HParam
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from datasets import dataloader
# from datasets import dataloader_spacenet as dataloader
from utils import metrics
import torch
import argparse
import os
import torch.nn.functional as F
import torch.nn as nn
import h5py
import torch
from sklearn.metrics import confusion_matrix
from utils.logger import MyWriter
from models.points_filtering import patch_point
from models.dinknet import DinkNet34
from torchsummary import summary
# from datasets.roadtracer.train.patch_point_label import patch_points
from models.UNet import UNet
from models.RoadGraph import RoadGraph
from models.ResNet import ResNet18, ResNet34
from models.res_unet import ResUnet



def main(hp, num_epochs, resume, name):

    checkpoint_dir = "{}/{}".format(hp.checkpoints, name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    os.makedirs("{}/{}".format(hp.log, name), exist_ok=True)
    writer = MyWriter("{}/{}".format(hp.log, name))

    # set up binary cross entropy and dice loss
    criterion = metrics.BCEDiceLoss()
    criterion_f1 = metrics.BCEDiceLoss_f1()
    # criterion = dice_bce_loss()
    criterion_bce = nn.BCELoss()
    criterion_mse = nn.MSELoss(size_average=None, reduce=None, reduction='mean')

    # optimizer
    # optimizer = torch.optim.SGD(model.parameters(), lr=hp.lr, momentum=0.9, weight_decay= 1e-5)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.lr)

    # decay LR
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.99)

    # starting params
    best_loss = 999
    start_epoch = 0
    # optionally resume from a checkpoint
    if resume:
        if os.path.isfile(resume):
            print("=> loading checkpoint '{}'".format(resume))
            checkpoint = torch.load(resume)

            start_epoch = checkpoint["epoch"]

            best_loss = checkpoint["best_loss"]
            model.load_state_dict(checkpoint["state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            print(
                "=> loaded checkpoint '{}' (epoch {})".format(
                    resume, checkpoint["epoch"]
                )
            )
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    mass_dataset_train = dataloader.ImageDataset(
        hp, transform=transforms.Compose([dataloader.ToTensorTarget()])
    )

    mass_dataset_val = dataloader.ImageDataset(
        hp, False, transform=transforms.Compose([dataloader.ToTensorTarget()])
    )

    # creating loaders
    train_dataloader = DataLoader(
        mass_dataset_train, batch_size=hp.batch_size, num_workers=0, shuffle=True,
    pin_memory=True)

    val_dataloader = DataLoader(
        mass_dataset_val, batch_size=4, num_workers=0, shuffle=False,
        pin_memory=True
    )

    step = 0
    for epoch in range(start_epoch, num_epochs):
        print("Epoch {}/{}".format(epoch, num_epochs - 1))
        print("-" * 10)

        # step the learning rate scheduler
        lr_scheduler.step()

        # run training and valid
        # logging accuracy and loss
        train_acc = metrics.MetricTracker()
        train_loss = metrics.MetricTracker()
        # iterate over data

        loader = tqdm(train_dataloader, desc="training")
        for idx, data in enumerate(loader):

            # get the inputs and wrap in Variable
            inputs = data["image"].cuda()
            labels = data["mask"].cuda()
            labels_points = data["mask_points"].cuda()
            # label_key_points = data["mask_key_points"].cuda()
            edge_labels = data["edge"].cuda()
            # point_labels = data["point"].cuda()

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward
            # outputs_points, outputs_key_points, outputs_points_position, outputs_edges = model(inputs)
            outputs_lines, outputs_points, outputs_edges = model(inputs)
            # outputs_lines, outputs_edges = model(inputs)
            # outputs_points, outputs_edges = model(inputs)

            # points loss
            line_loss = criterion_f1(outputs_lines, labels)
            point_loss = criterion_f1(outputs_points, labels_points)
            # key_points_loss = criterion_f1(outputs_key_points, label_key_points)

            edge_loss = 0
            for dim in range(8):
                # edge_loss += outputs_edges
                edge_loss += criterion_bce(outputs_edges[:, dim:dim+1, :, :], edge_labels[:, dim:dim+1, :, :])

            # loss = points_loss + patch_loss + edge_loss + point_position_loss
            loss = line_loss + point_loss + edge_loss
            # loss = line_loss + edge_loss + patch_loss
            loss.backward()
            optimizer.step()

            train_acc.update(metrics.dice_coeff(outputs_lines, labels), outputs_lines.size(0))
            train_loss.update(loss.data.item(), outputs_lines.size(0))

            # tensorboard logging
            if step % hp.logging_step == 0:
                writer.log_training(train_loss.avg, train_acc.avg, step)
                loader.set_description(
                    "Training Loss: {:.4f} Acc: {:.4f}".format(
                        train_loss.avg, train_acc.avg
                    )
                )

            if step % hp.validation_interval == 0:
                valid_metrics = validation(
                    val_dataloader, model, criterion_f1, writer, step
                )
                
                # Only save if current validation loss is better than previous best
                if valid_metrics["valid_loss"] < best_loss:
                    # Remove previous best checkpoint if exists
                    best_checkpoint = os.path.join(checkpoint_dir, f"{name}_best.pth")
                    if os.path.exists(best_checkpoint):
                        os.remove(best_checkpoint)
                    
                    # Save new best checkpoint
                    save_path = os.path.join(checkpoint_dir, f"{name}_best.pth")
                    best_loss = valid_metrics["valid_loss"]
                    torch.save(
                        {
                            "step": step,
                            "epoch": epoch,
                            "arch": "ResUnet",
                            "state_dict": model.state_dict(),
                            "best_loss": best_loss,
                            "optimizer": optimizer.state_dict(),
                        },
                        save_path,
                    )
                    print(f"Saved new best checkpoint (loss: {best_loss:.4f}) to: {save_path}")

            step += 1

val_epoch = -1
best_val_loss = [666]

def validation(valid_loader, model, criterion, logger, step):

    global val_epoch
    val_epoch += 1

    # logging accuracy and loss
    valid_acc = metrics.MetricTracker()
    valid_loss = metrics.MetricTracker()
    # valid_accuracy = metrics.MetricTracker()
    # switch to evaluate mode
    model.eval()

    criterion_mse = nn.MSELoss()
    criterion_f1 = metrics.BCEDiceLoss_f1()
    criterion_bce = nn.BCELoss()
    for idx, data in enumerate(tqdm(valid_loader, desc="valid")):

        inputs = data["image"].cuda()
        labels = data["mask"].cuda()
        labels_points = data["mask_points"].cuda()
        edge_labels = data["edge"].cuda()

        outputs_lines, outputs_points, outputs_edges = model(inputs)
        # outputs_lines, outputs_edges = model(inputs)

        lines_val_loss = criterion_f1(outputs_lines, labels)
        points_val_loss = criterion_f1(outputs_points, labels_points)
        # key_points_val_loss = criterion_f1(outputs_key_points, label_key_points)

        # edge_val_loss = criterion_f1(outputs_edges, edge_labels)
        edge_val_loss = 0
        for dim in range(8):
            # edge_loss += outputs_edges
            edge_val_loss += criterion_bce(outputs_edges[:, dim:dim+1, :, :], edge_labels[:, dim:dim+1, :, :])

        loss = lines_val_loss + points_val_loss + edge_val_loss

        valid_acc.update(metrics.dice_coeff(outputs_lines, labels), outputs_lines.size(0))
        valid_loss.update(loss.data.item(), outputs_lines.size(0))
        # val_loss_lst.append(valid_loss)
        if idx == 49:
            logger.log_images(inputs.cpu(), labels_points.cpu(), outputs_lines.cpu(), step)

    logger.log_validation(valid_loss.avg, valid_acc.avg, step)


    print("loss: {:.4f} F1: {:.4f}".format(valid_loss.avg, valid_acc.avg))
    best_val_loss.append(valid_loss.avg)
    if valid_loss.avg == min(best_val_loss):
        # best_val_loss = total_loss/len(valid_loader)
        print("best valid loss in epoch " + str(val_epoch) + ":", valid_loss.avg)
        file = open("log.txt", mode='w', encoding='utf-8')
        file.write("最好的验证损失在第" + str(val_epoch) + "个epoch: " + str(valid_loss.avg))
        file.close()
    model.train() #切换成训练模式
    return {"valid_loss": valid_loss.avg, "valid_acc": valid_acc.avg}


if __name__ == "__main__":

    model = UNet(3, 1).cuda()
    summary(model, (3, 512, 512))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model= model.to(device)

    parser = argparse.ArgumentParser(description="Road and Building Extraction")
    parser.add_argument(
        "-c", "--config", type=str, required=True, help="yaml file for configuration"
    )
    parser.add_argument(
        "--epochs",
        default=51,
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
    parser.add_argument("--patch", default=4, type=int, help="patch size")

    args = parser.parse_args()

    hp = HParam(args.config)
    with open(args.config, "r") as f:
        hp_str = "".join(f.readlines())

    main(hp, num_epochs=args.epochs, resume=args.resume, name=args.name)
