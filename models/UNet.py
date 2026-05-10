""" Full assembly of the parts to form the complete network """
"""Refer https://github.com/milesial/Pytorch-UNet/blob/master/unet/unet_model.py"""

import torch.nn.functional as F
from .unet_parts import *


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 512)
        self.up1 = Up(1024, 256, bilinear)
        self.up2 = Up(512, 128, bilinear)
        self.up3 = Up(256, 64, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.up5 = Up(1024, 256, bilinear)
        self.up6 = Up(512, 128, bilinear)
        self.up7 = Up(256, 64, bilinear)
        self.up8 = Up(128, 64, bilinear)
        self.outc_lines = OutConv(64, n_classes)
        self.outc_points = OutConv(64, n_classes)
        self.outc_edges = OutConv(64, 8)

        self.up1_edge = Up(1024, 256, bilinear)
        self.bn = nn.BatchNorm2d(256)
        self.up2_edge = Up(512, 64)
        self.sigmoid = nn.Sigmoid()
        # self.edge_out = DoubleConv(512, 8)
        self.edge_out = nn.Conv2d(in_channels=64, out_channels=8, kernel_size=1)

    def forward(self, x):
        # x = self.attn(x)
        # print(x.shape)
        x1 = self.inc(x)     # [64, 512, 512]
        x2 = self.down1(x1)  # [128, 256, 256]
        x3 = self.down2(x2)  # [256, 128, 128]
        x4 = self.down3(x3)  # [512, 64, 64]
        x5 = self.down4(x4)  # [512, 32, 32]

        x = self.up1(x5, x4)  # [256, 64, 64]
        x = self.up2(x, x3)  # [128, 128, 128]
        x = self.up3(x, x2)  # [64, 256, 256]
        x = self.up4(x, x1)  # [64, 512, 512]
        line = self.outc_lines(x)

        point = self.up5(x5, x4)
        point = self.up6(point, x3)
        point = self.up7(point, x2)
        point = self.up8(point, x1)
        point = self.outc_points(point)

        '''
        下列操作，称为 1 2 3 4 5
        输出 [1, 8, 128, 128]  patch = 4 的情况 执行 1 2 5
        输出 [1, 8, 64,  64 ]  patch = 8 的情况 执行 1 5（由于第五步是1*1卷积核，修改输入的通道数即可 改成256 原先是64）
        输出 [1, 8, 32,  32 ]  patch = 16的情况 执行 5 修改（x5） self.outc_edges = OutConv(512, 8)
        '''
        edge = self.up1_edge(x5, x4) # [256, 64, 64]       1
        edge = self.up2_edge(edge, x3) # [128, 128, 128]   2
        # edge = self.edge_out(edge) # [8, 32, 32]         3
        # edge = self.sigmoid(edge)  #                     4
        edge = self.outc_edges(edge) #                     5

        return line, point, edge

if __name__ == '__main__':
    # net = UNet(n_channels=3, n_classes=1)

    input_height = 512
    input_width = 512
    n_channels = 3  # RGB channels
    n_classes = 1  # Output classes for line and point

    # Instantiate the UNet model
    net = UNet(n_channels=n_channels, n_classes=n_classes)

    # Create a random tensor to simulate a 512x512 RGB image
    input_tensor = torch.randn(1, n_channels, input_height, input_width)

    # Run the model with the sample input
    line_output, point_output, edge_output = net(input_tensor)

    # Print the output shapes to verify
    print("Line Output Shape:", line_output.shape)
    print("Point Output Shape:", point_output.shape)
    print("Edge Output Shape:", edge_output.shape)