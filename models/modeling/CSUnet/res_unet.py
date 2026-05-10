import torch
import torch.nn as nn
import numpy as np
from .modules import ResidualConv, Upsample
from .unet_parts import Down
from .ASPP import ASPP

class CrossWindowAttention(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CrossWindowAttention, self).__init__()
        self.query = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(1, 1))
        self.key = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(1, 1))
        self.value = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(1, 1))
        self.softmax = nn.Softmax(dim=-1)
        self.BN = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
        self.pool = nn.AvgPool2d(2)

    def forward(self, x):
        # [batch_size * num_windows, Mh*Mw, total_embed_dim] = [1*1024, 16*16, 32]
        # print(x.shape)
        B, C, H, W = x.shape #  [B, 256, 128, 128]
        # x = x.view(-1, C, int((B_*N)**0.5), int((B_*N)**0.5))
        query = self.relu(self.BN(self.query(x)))
        key = self.relu(self.BN(self.key(x)))
        value = self.relu(self.BN(self.value(x)))
        cAttn = nn.AdaptiveAvgPool2d((1, 1))(value)
        hAttn = nn.AdaptiveAvgPool2d((H, 1))(query)
        wAttn = nn.AdaptiveAvgPool2d((1, W))(key)
        # print(cAttn.shape)
        # print(hAttn.shape)
        # print(wAttn.shape)
        Attn = self.softmax(torch.matmul(hAttn, wAttn))
        # print(Attn.shape)
        # print(Attn.shape)
        output = Attn + x
        return output

class CSUnet(nn.Module):
    def __init__(self, channel, filters=[64, 128, 256, 512]):
        super(CSUnet, self).__init__()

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

        self.upsample_1 = Upsample(filters[3], filters[3], 2, 2)
        self.up_residual_conv1 = ResidualConv(filters[3] + filters[2], filters[2], 1, 1)

        self.upsample_2 = Upsample(filters[2], filters[2], 2, 2)
        self.up_residual_conv2 = ResidualConv(filters[2] + filters[1], filters[1], 1, 1)

        self.upsample_3 = Upsample(filters[1], filters[1], 2, 2)
        self.up_residual_conv3 = ResidualConv(filters[1] + filters[0], filters[0], 1, 1)

        self.output_layer = nn.Sequential(
            nn.Conv2d(filters[0], 1, 1, 1),
            nn.Sigmoid(),
        )
        self.attn64 = CrossWindowAttention(64, 64)
        self.attn128 = CrossWindowAttention(128, 128)
        self.attn256 = CrossWindowAttention(256, 256)
        self.aspp = ASPP(512, 512)
    def forward(self, x):
        # Encode
        # torch.Size([1, 64, 512, 512])
        # torch.Size([1, 128, 256, 256])
        # torch.Size([1, 256, 128, 128])
        x1 = self.input_layer(x) + self.input_skip(x)
        x1 = self.attn64(x1)

        x2 = self.residual_conv_1(x1)
        x2 = self.attn128(x2)
        x3 = self.residual_conv_2(x2)
        x3 = self.attn256(x3)
        # Bridge
        x4 = self.bridge(x3)
        x4 = self.aspp(x4)
        # Decode
        x4 = self.upsample_1(x4)

        x5 = torch.cat([x4, x3], dim=1)

        x6 = self.up_residual_conv1(x5)

        x6 = self.upsample_2(x6)

        x7 = torch.cat([x6, x2], dim=1)

        x8 = self.up_residual_conv2(x7)

        x8 = self.upsample_3(x8)
        x9 = torch.cat([x8, x1], dim=1)

        x10 = self.up_residual_conv3(x9)

        output = self.output_layer(x10)

        return output

if __name__ == '__main__':
    x = torch.rand(1, 3, 512, 512)
    model = ResUnet(3)
    output = model(x)
    print(output.shape)

