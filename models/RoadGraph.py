import torch
import torch.nn as nn
import torch.nn.functional as F
from .modeling.sync_batchnorm.batchnorm import SynchronizedBatchNorm2d
from .modeling.aspp import build_aspp
from .modeling.decoder import build_lines_decoder, build_points_decoder
from .modeling.backbone import build_backbone
from .modeling.connect import build_connect
from models.unet_parts import *

class RoadGraph(nn.Module):
    def __init__(self, backbone='resnet', output_stride=16, num_classes=21, num_neighbor=9,
                 sync_bn=True, freeze_bn=False):
        super(RoadGraph, self).__init__()

        if sync_bn == True:
            BatchNorm = SynchronizedBatchNorm2d
        else:
            BatchNorm = nn.BatchNorm2d

        self.backbone = build_backbone(backbone, output_stride, BatchNorm)
        self.aspp = build_aspp(backbone, output_stride, BatchNorm)
        self.decoder_lines = build_lines_decoder(num_classes, backbone, BatchNorm)
        self.decoder_poines = build_points_decoder(num_classes, backbone, BatchNorm)

        self.connect = build_connect(num_classes, num_neighbor, BatchNorm)

        self.freeze_bn = freeze_bn

        # self.up1 = Up(1024, 256)
        # self.up2 = Up(512, 128)
        # self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        # self.br = DoubleConv(128, 64)
        # self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        # self.br2 = DoubleConv(64, 8)
        self.outc = OutConv(256, 8)
        self.lines_outc = OutConv(64, 1)
        self.points_outc = OutConv(64, 1)

    def forward(self, input):
        e1, e2, e3, e4 = self.backbone(input)
        e4 = self.aspp(e4)
        lines = self.decoder_lines(e1, e2, e3, e4)
        lines = self.lines_outc(lines)
        points = self.decoder_poines(e1, e2, e3, e4)
        points = self.points_outc(points)

        # edges = self.up1(e4)
        # edges = self.br(edges)
        # edges = self.up2(edges)
        edges = self.outc(e4)
        # print(lines.shape)
        # print(edges.shape)
        # seg, connect, connect_d1 = self.connect(x)
        # return seg, connect, connect_d1
        return lines, points, edges

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, SynchronizedBatchNorm2d):
                m.eval()
            elif isinstance(m, nn.BatchNorm2d):
                m.eval()

    def get_1x_lr_params(self):
        modules = [self.backbone]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if self.freeze_bn:
                    if isinstance(m[1], nn.Conv2d):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p
                else:
                    if isinstance(m[1], nn.Conv2d) or isinstance(m[1], SynchronizedBatchNorm2d) \
                            or isinstance(m[1], nn.BatchNorm2d):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p

    def get_2x_lr_params(self):
        modules = [self.aspp, self.decoder, self.connect]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if self.freeze_bn:
                    if isinstance(m[1], nn.Conv2d):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p
                else:
                    if isinstance(m[1], nn.Conv2d) or isinstance(m[1], SynchronizedBatchNorm2d) \
                            or isinstance(m[1], nn.BatchNorm2d):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p


if __name__ == "__main__":
    model = RoadGraph(backbone='resnet', output_stride=16)
    model.eval()
    input = torch.rand(1, 3, 512, 512)
    output = model(input)
    print(output.size())


