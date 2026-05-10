import torchvision
import torch.nn as nn
import torch
from models.unet_parts import *

__all__ = ["ResNet18", "ResNet50", "resnext50_32x4d"]


class ResNet18(nn.Module):
    output_size = 512

    def __init__(self, pretrained=True):
        super(ResNet18, self).__init__()
        pretrained = torchvision.models.resnet18(pretrained=pretrained)

        for module_name in [
            "conv1",
            "bn1",
            "relu",
            "maxpool",
            "layer1",
            "layer2",
            "layer3",
            "layer4",
            "avgpool",
        ]:
            self.add_module(module_name, getattr(pretrained, module_name))

        # lines
        self.up1 = Up(768, 512)
        self.up2 = Up(640, 256)
        self.up3 = Up(320, 128)
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up4_conv = DoubleConv(128, 64)
        self.up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up5_conv = DoubleConv(64, 32)
        self.lines_ouct = OutConv(32, 1)

        # points
        self.up1_1 = Up(768, 512)
        self.up2_1 = Up(640, 256)
        self.up3_1 = Up(320, 128)
        self.up4_1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up4_conv_1 = DoubleConv(128, 64)
        self.up5_1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up5_conv_1 = DoubleConv(64, 32)
        self.points_ouct = OutConv(32, 1)

        # edges
        self.up6 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up6_conv = DoubleConv(512, 128)
        self.up7 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up7_conv = DoubleConv(128, 32)
        # self.up8 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        # self.up8_conv = DoubleConv(128, 64)
        self.edges_ouct = OutConv(32, 8)


    def forward(self, x, get_ha=False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))  # [1, 64, 128, 128]
        b1 = self.layer1(x)  # [1, 64, 128, 128]
        b2 = self.layer2(b1)  # [1, 128, 64, 64]
        b3 = self.layer3(b2)  # [1, 256, 32, 32]
        b4 = self.layer4(b3)  # [1, 512, 16, 16]

        a1 = self.up1(b4, b3)
        a1 = self.up2(a1, b2)
        a1 = self.up3(a1, b1)
        a1 = self.up4_conv(self.up4(a1))
        a1 = self.up5_conv(self.up5(a1))
        lines = self.lines_ouct(a1)

        a1_1 = self.up1_1(b4, b3)
        a1_1 = self.up2_1(a1_1, b2)
        a1_1 = self.up3_1(a1_1, b1)
        a1_1 = self.up4_conv_1(self.up4(a1_1))
        a1_1 = self.up5_conv_1(self.up5(a1_1))
        points = self.points_ouct(a1_1)

        c1 = self.up6_conv(self.up6(b4)) # [128, 32, 32]
        c1 = self.up7(c1)  # [128, 64, 64]
        c1 = self.up7_conv(c1)
        # print(c1.shape)
        # c1 = self.up7_conv(self.up7(c1))
        edges = self.edges_ouct(c1)



        if get_ha:
            return b1, b2, b3, b4

        return lines, points, edges


class ResNet34(nn.Module):
    output_size = 512

    def __init__(self, pretrained=True):
        super(ResNet34, self).__init__()
        pretrained = torchvision.models.resnet34(pretrained=pretrained)

        for module_name in [
            "conv1",
            "bn1",
            "relu",
            "maxpool",
            "layer1",
            "layer2",
            "layer3",
            "layer4",
            "avgpool",
        ]:
            self.add_module(module_name, getattr(pretrained, module_name))

    def forward(self, x, get_ha=False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        b1 = self.layer1(x)
        b2 = self.layer2(b1)
        b3 = self.layer3(b2)
        b4 = self.layer4(b3)
        pool = self.avgpool(b4)

        if get_ha:
            return b1, b2, b3, b4, pool

        return pool


class ResNet50(nn.Module):
    output_size = 2048

    def __init__(self, pretrained=True):
        super(ResNet50, self).__init__()
        pretrained = torchvision.models.resnet50(pretrained=pretrained)

        for module_name in [
            "conv1",
            "bn1",
            "relu",
            "maxpool",
            "layer1",
            "layer2",
            "layer3",
            "layer4",
            "avgpool",
        ]:
            self.add_module(module_name, getattr(pretrained, module_name))

    def forward(self, x, get_ha=False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        b1 = self.layer1(x)
        b2 = self.layer2(b1)
        b3 = self.layer3(b2)
        b4 = self.layer4(b3)
        pool = self.avgpool(b4)

        if get_ha:
            return b1, b2, b3, b4, pool

        return pool


class resnext50_32x4d(nn.Module):
    output_size = 2048

    def __init__(self, pretrained=True):
        super(resnext50_32x4d, self).__init__()
        pretrained = torchvision.models.resnext50_32x4d(pretrained=pretrained)

        for module_name in [
            "conv1",
            "bn1",
            "relu",
            "maxpool",
            "layer1",
            "layer2",
            "layer3",
            "layer4",
            "avgpool",
        ]:
            self.add_module(module_name, getattr(pretrained, module_name))

    def forward(self, x, get_ha=False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        b1 = self.layer1(x)
        b2 = self.layer2(b1)
        b3 = self.layer3(b2)
        b4 = self.layer4(b3)
        pool = self.avgpool(b4)

        if get_ha:
            return b1, b2, b3, b4, pool

        return pool


class resnet152(nn.Module):
    output_size = 2048

    def __init__(self, pretrained=True):
        super(resnet152, self).__init__()
        pretrained = torchvision.models.resnet152(pretrained=pretrained)

        for module_name in [
            "conv1",
            "bn1",
            "relu",
            "maxpool",
            "layer1",
            "layer2",
            "layer3",
            "layer4",
            "avgpool",
        ]:
            self.add_module(module_name, getattr(pretrained, module_name))

    def forward(self, x, get_ha=False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        b1 = self.layer1(x)
        b2 = self.layer2(b1)
        b3 = self.layer3(b2)
        b4 = self.layer4(b3)
        pool = self.avgpool(b4)

        if get_ha:
            return b1, b2, b3, b4, pool

        return pool

if __name__ == "__main__":
    model = ResNet18()
    model.eval()
    input = torch.rand(1, 3, 512, 512)
    lines, points, edges = model(input)
    print(lines.size())
    print(points.size())
    print(edges.size())
