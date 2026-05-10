import torch
import torch.nn as nn
import numpy as np
from .modules import ResidualConv, Upsample
from .unet_parts import DoubleConv, OutConv, Up


class ResUnet(nn.Module):
    def __init__(self, channel, filters=[64, 128, 256, 512]):
        super(ResUnet, self).__init__()

        self.input_layer = nn.Sequential(
            nn.Conv2d(channel, filters[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(filters[0]),
            nn.ReLU(),
            nn.Conv2d(filters[0], filters[0], kernel_size=3, padding=1),
        )
        self.input_skip = nn.Sequential(
            nn.Conv2d(channel, filters[0], kernel_size=3, padding=1)
        )

        self.residual_conv_1 = ResidualConv(filters[0], filters[1], 2, 1)
        # self.residual_conv_1_1 = ResidualConv(filters[0], filters[1], 2, 15)
        self.residual_conv_2 = ResidualConv(filters[1], filters[2], 2, 1)
        self.conv1 = nn.Conv2d(512, 512, kernel_size=2, stride=1)
        # self.residual_conv_2_1 = ResidualConv(filters[1], filters[2], 2, 3)

        self.bridge = ResidualConv(filters[2], filters[3], 2, 1)

        self.Edges = ResidualConv(512, 64, 2, 1)

        self.upsample_1 = Upsample(filters[3], filters[3], 2, 2)
        self.up_residual_conv1 = ResidualConv(filters[3] + filters[2], filters[2], 1, 1)

        self.upsample_2 = Upsample(filters[2], filters[2], 2, 2)
        self.up_residual_conv2 = ResidualConv(filters[2] + filters[1], filters[1], 1, 1)

        self.upsample_3 = Upsample(filters[1], filters[1], 2, 2)
        self.up_residual_conv3 = ResidualConv(filters[1] + filters[0], filters[0], 1, 1)

        self.upsample_4 = Upsample(filters[3], filters[3], 2, 2)
        self.up_residual_conv4 = ResidualConv(filters[3] + filters[2], filters[2], 1, 1)

        self.upsample_5 = Upsample(filters[2], filters[2], 2, 2)
        self.up_residual_conv5 = ResidualConv(filters[2] + filters[1], filters[1], 1, 1)

        self.upsample_6 = Upsample(filters[1], filters[1], 2, 2)
        self.up_residual_conv6 = ResidualConv(filters[1] + filters[0], filters[0], 1, 1)

        self.upsample_7 = Upsample(filters[3], filters[3], 2, 2)
        self.up_residual_conv7 = ResidualConv(filters[3] + filters[2], filters[2], 1, 1)

        self.output_layer_lines = nn.Sequential(
            nn.Conv2d(filters[0], 1, 1, 1),
            nn.Sigmoid(),
        )

        self.output_layer_points = nn.Sequential(
            nn.Conv2d(filters[0], 1, 1, 1),
            nn.Sigmoid(),
        )

        self.output_layer_edges = nn.Sequential(
            # nn.Upsample(64, 32, ),
            nn.Conv2d(256, 8, 1, 1),
            nn.Sigmoid(),
        )
        self.Edges = DoubleConv(256, 64)
        # self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)

    def forward(self, x):
        # Encode
        # print(x.shape)
        x1 = self.input_layer(x) + self.input_skip(x)
        x2 = self.residual_conv_1(x1)
        x3 = self.residual_conv_2(x2)
        # Bridge
        x4 = self.bridge(x3)
        # print(x4.shape)
        # Lines_Decode
        lines = self.upsample_1(x4)
        lines = torch.cat([lines, x3], dim=1)
        lines = self.up_residual_conv1(lines)
        lines = self.upsample_2(lines)
        lines = torch.cat([lines, x2], dim=1)
        lines = self.up_residual_conv2(lines)
        lines = self.upsample_3(lines)
        lines = torch.cat([lines, x1], dim=1)
        lines_1 = self.up_residual_conv3(lines)
        lines = self.output_layer_lines(lines_1)

        # Points_Decode
        # print(x4.shape)
        # points = self.upsample_4(x4)
        # points = torch.cat([points, x3], dim=1)
        # points = self.up_residual_conv4(points)
        # # print(points.shape)
        # x5 = self.upsample_5(points)
        # points = torch.cat([x5, x2], dim=1)
        # points = self.up_residual_conv5(points)
        # points = self.upsample_6(points)
        # points = torch.cat([points, x1], dim=1)
        # points = self.up_residual_conv6(points)
        points = self.output_layer_points(lines_1)

        # Edges_Decoder
        # print(x4.shape)
        edges = self.upsample_7(x4)
        edges = torch.cat([edges, x3], dim=1)
        edges = self.up_residual_conv7(edges)
        edges = self.output_layer_edges(edges)
        return lines, points, edges

if __name__ == "__main__":
    model = ResUnet(3)
    x = torch.rand(1, 3, 512, 512)
    lines, points, edges = model(x)
    print(lines.shape)
    print(points.shape)
    print(edges.shape)

