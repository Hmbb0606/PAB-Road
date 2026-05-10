"""
Codes of LinkNet based on https://github.com/snakers4/spacenet-three
"""
import torch
import torch.nn as nn
from torch.autograd import Variable
from torchvision import models
import torch.nn.functional as F

from functools import partial

nonlinearity = partial(F.relu,inplace=True)

class Dblock_more_dilate(nn.Module):
    def __init__(self,channel):
        super(Dblock_more_dilate, self).__init__()
        self.dilate1 = nn.Conv2d(channel, channel, kernel_size=3, dilation=1, padding=1)
        self.dilate2 = nn.Conv2d(channel, channel, kernel_size=3, dilation=2, padding=2)
        self.dilate3 = nn.Conv2d(channel, channel, kernel_size=3, dilation=4, padding=4)
        self.dilate4 = nn.Conv2d(channel, channel, kernel_size=3, dilation=8, padding=8)
        self.dilate5 = nn.Conv2d(channel, channel, kernel_size=3, dilation=16, padding=16)
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()
                    
    def forward(self, x):
        dilate1_out = nonlinearity(self.dilate1(x))
        dilate2_out = nonlinearity(self.dilate2(dilate1_out))
        dilate3_out = nonlinearity(self.dilate3(dilate2_out))
        dilate4_out = nonlinearity(self.dilate4(dilate3_out))
        dilate5_out = nonlinearity(self.dilate5(dilate4_out))
        out = x + dilate1_out + dilate2_out + dilate3_out + dilate4_out + dilate5_out
        return out

class Dblock(nn.Module):
    def __init__(self,channel):
        super(Dblock, self).__init__()
        self.dilate1 = nn.Conv2d(channel, channel, kernel_size=3, dilation=1, padding=1)
        self.dilate2 = nn.Conv2d(channel, channel, kernel_size=3, dilation=2, padding=2)
        self.dilate3 = nn.Conv2d(channel, channel, kernel_size=3, dilation=4, padding=4)
        self.dilate4 = nn.Conv2d(channel, channel, kernel_size=3, dilation=8, padding=8)
        #self.dilate5 = nn.Conv2d(channel, channel, kernel_size=3, dilation=16, padding=16)
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()
                    
    def forward(self, x):
        dilate1_out = nonlinearity(self.dilate1(x))
        dilate2_out = nonlinearity(self.dilate2(dilate1_out))
        dilate3_out = nonlinearity(self.dilate3(dilate2_out))
        dilate4_out = nonlinearity(self.dilate4(dilate3_out))
        #dilate5_out = nonlinearity(self.dilate5(dilate4_out))
        out = x + dilate1_out + dilate2_out + dilate3_out + dilate4_out# + dilate5_out
        return out

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, n_filters):
        super(DecoderBlock,self).__init__()

        self.conv1 = nn.Conv2d(in_channels, in_channels // 4, 1)
        self.norm1 = nn.BatchNorm2d(in_channels // 4)
        self.relu1 = nonlinearity

        self.deconv2 = nn.ConvTranspose2d(in_channels // 4, in_channels // 4, 3, stride=2, padding=1, output_padding=1)
        self.norm2 = nn.BatchNorm2d(in_channels // 4)
        self.relu2 = nonlinearity

        self.conv3 = nn.Conv2d(in_channels // 4, n_filters, 1)
        self.norm3 = nn.BatchNorm2d(n_filters)
        self.relu3 = nonlinearity

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.deconv2(x)
        x = self.norm2(x)
        x = self.relu2(x)
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.relu3(x)
        return x
    
class DinkNet34_less_pool(nn.Module):
    def __init__(self, num_classes=1):
        super(DinkNet34_more_dilate, self).__init__()

        filters = [64, 128, 256, 512]
        resnet = models.resnet34(pretrained=True)
        
        self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        
        self.dblock = Dblock_more_dilate(256)

        self.decoder3 = DecoderBlock(filters[2], filters[1])
        self.decoder2 = DecoderBlock(filters[1], filters[0])
        self.decoder1 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.finalrelu1 = nonlinearity
        self.finalconv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalrelu2 = nonlinearity
        self.finalconv3 = nn.Conv2d(32, num_classes, 3, padding=1)

    def forward(self, x):
        # Encoder
        x = self.firstconv(x)
        x = self.firstbn(x)
        x = self.firstrelu(x)
        x = self.firstmaxpool(x)
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        
        #Center
        e3 = self.dblock(e3)

        # Decoder
        d3 = self.decoder3(e3) + e2
        d2 = self.decoder2(d3) + e1
        d1 = self.decoder1(d2)

        # Final Classification
        out = self.finaldeconv1(d1)
        out = self.finalrelu1(out)
        out = self.finalconv2(out)
        out = self.finalrelu2(out)
        out = self.finalconv3(out)

        return F.sigmoid(out)
    
class DinkNet34(nn.Module):
    def __init__(self, num_classes=1, num_channels=3):
        super(DinkNet34, self).__init__()

        filters = [64, 128, 256, 512]
        # resnet = models.resnet34(pretrained=True)
        resnet = models.resnet18(weights=True)
        self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        self.dblock = Dblock(512)

        # points decoder
        self.decoder4_1 = DecoderBlock(filters[3], filters[2])
        self.decoder3_1 = DecoderBlock(filters[2], filters[1])
        self.decoder2_1 = DecoderBlock(filters[1], filters[0])
        self.decoder1_1 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1_1 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.finalrelu1_1 = nonlinearity
        self.finalconv2_1 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalrelu2_1 = nonlinearity
        self.finalconv3_1 = nn.Conv2d(32, num_classes, 3, padding=1)

        # key points decoder
        self.decoder4_2 = DecoderBlock(filters[3], filters[2])
        self.decoder3_2 = DecoderBlock(filters[2], filters[1])
        self.decoder2_2 = DecoderBlock(filters[1], filters[0])
        self.decoder1_2 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1_2 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.finalrelu1_2 = nonlinearity
        self.finalconv2_2 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalrelu2_2 = nonlinearity
        self.finalconv3_2 = nn.Conv2d(32, num_classes, 3, padding=1)

        # edge decoder
        self.decoder4_3 = DecoderBlock(filters[3], filters[2])
        self.decoder3_3 = DecoderBlock(filters[2], filters[1])
        self.decoder2_3 = DecoderBlock(filters[1], filters[0])

        self.conv_e4_points_position = nn.Conv2d(512, 2, kernel_size=3, padding=1)
        self.conv_e4 = nn.Conv2d(2, 8, kernel_size=1)

        self.conv_d4_points_position = nn.Conv2d(256, 2, kernel_size=3, padding=1)
        self.conv_d4 = nn.Conv2d(2, 8, kernel_size=3, padding=1)

        self.conv_d3_points_position = nn.Conv2d(128, 2, kernel_size=3, padding=1)
        self.conv_d3_points_position_1 = nn.Conv2d(128, 2, kernel_size=3, padding=1)
        self.conv_d3 = nn.Conv2d(64, 8, kernel_size=3, padding=1)

    def forward(self, x):
        # Encoder
        x = self.firstconv(x)
        x = self.firstbn(x)
        x = self.firstrelu(x)
        x = self.firstmaxpool(x)
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        # Center
        e4 = self.dblock(e4)

        # points Decoder
        d4 = self.decoder4_1(e4) + e3
        d3 = self.decoder3_1(d4) + e2
        d2 = self.decoder2_1(d3) + e1
        d1 = self.decoder1_1(d2)

        out = self.finaldeconv1_1(d1)
        out = self.finalrelu1_1(out)
        out = self.finalconv2_1(out)
        out = self.finalrelu2_1(out)
        points = self.finalconv3_1(out)

        # lines Decoder
        d4 = self.decoder4_2(e4) + e3
        d3 = self.decoder3_2(d4) + e2
        d2 = self.decoder2_2(d3) + e1
        d1 = self.decoder1_2(d2)

        out = self.finaldeconv1_2(d1)
        out = self.finalrelu1_2(out)
        out = self.finalconv2_2(out)
        out = self.finalrelu2_2(out)
        lines = self.finalconv3_2(out)

        # edge Decoder:
        d4 = self.decoder4_3(e4) + e3  # [256, 32, 32]

        d4 = self.decoder3_3(d4) + e2  # [128, 64, 64]

        d4 = self.decoder2_3(d4) + e1  # [64, 128, 128]

        edge = self.conv_d3(d4)
        # print(points.shape)
        # print(edge.shape)
        # return torch.sigmoid(points), torch.sigmoid(key_points), torch.sigmoid(point_position), torch.sigmoid(edge)
        return torch.sigmoid(lines), torch.sigmoid(points), torch.sigmoid(edge)
        # return torch.sigmoid(lines), torch.sigmoid(edge)


class DinkNet34_all(nn.Module):
    def __init__(self, num_classes=1, num_channels=3):
        super(DinkNet34_all, self).__init__()

        filters = [64, 128, 256, 512]
        # resnet = models.resnet34(pretrained=True)
        resnet = models.resnet18(weights=True)
        self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        self.dblock = Dblock(512)

        # points decoder
        self.decoder4_1 = DecoderBlock(filters[3], filters[2])
        self.decoder3_1 = DecoderBlock(filters[2], filters[1])
        self.decoder2_1 = DecoderBlock(filters[1], filters[0])
        self.decoder1_1 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1_1 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.finalrelu1_1 = nonlinearity
        self.finalconv2_1 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalrelu2_1 = nonlinearity
        self.finalconv3_1 = nn.Conv2d(32, num_classes, 3, padding=1)

        # key points decoder
        self.decoder4_2 = DecoderBlock(filters[3], filters[2])
        self.decoder3_2 = DecoderBlock(filters[2], filters[1])
        self.decoder2_2 = DecoderBlock(filters[1], filters[0])
        self.decoder1_2 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1_2 = nn.ConvTranspose2d(filters[2], 32, 4, 2, 1)
        self.finalrelu1_2 = nonlinearity
        self.finalconv2_2 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalrelu2_2 = nonlinearity
        self.finalconv3_2 = nn.Conv2d(32, 2, 3, padding=1)

        # edge decoder
        self.decoder4_3 = DecoderBlock(filters[3], filters[2])
        self.decoder3_3 = DecoderBlock(filters[2], filters[1])
        self.decoder2_3 = DecoderBlock(filters[1], filters[0])

        self.conv_e4_points_position = nn.Conv2d(512, 2, kernel_size=3, padding=1)
        self.conv_e4 = nn.Conv2d(2, 8, kernel_size=1)

        self.conv_d4_points_position = nn.Conv2d(256, 2, kernel_size=3, padding=1)
        self.conv_d4 = nn.Conv2d(2, 8, kernel_size=3, padding=1)

        self.conv_d3_points_position = nn.Conv2d(128, 2, kernel_size=3, padding=1)
        self.conv_d3_points_position_1 = nn.Conv2d(128, 2, kernel_size=3, padding=1)
        self.conv_d3 = nn.Conv2d(64, 8, kernel_size=3, padding=1)

    def forward(self, x):
        # Encoder
        x = self.firstconv(x)
        x = self.firstbn(x)
        x = self.firstrelu(x)
        x = self.firstmaxpool(x)
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        # Center
        e4 = self.dblock(e4)

        # points Decoder
        d4 = self.decoder4_1(e4) + e3
        d3 = self.decoder3_1(d4) + e2
        d2 = self.decoder2_1(d3) + e1
        d1 = self.decoder1_1(d2)

        out = self.finaldeconv1_1(d1)
        out = self.finalrelu1_1(out)
        out = self.finalconv2_1(out)
        out = self.finalrelu2_1(out)
        points = self.finalconv3_1(out)

        # key points Decoder
        d4 = self.decoder4_2(e4) + e3
        # d3 = self.decoder3_2(d4) + e2
        # d2 = self.decoder2_2(d3) + e1
        # d1 = self.decoder1_2(d2)
        #
        out = self.finaldeconv1_2(d4)
        out = self.finalrelu1_2(out)
        out = self.finalconv2_2(out)
        out = self.finalrelu2_2(out)
        key_points = self.finalconv3_2(out)

        # edge Decoder:
        d4 = self.decoder4_3(e4) + e3  # [256, 32, 32]

        d4 = self.decoder3_3(d4) + e2  # [128, 64, 64]
        #
        d4 = self.decoder2_3(d4) + e1  # [64, 128, 128]

        edge = self.conv_d3(d4)
        # return torch.sigmoid(points), torch.sigmoid(key_points), torch.sigmoid(point_position), torch.sigmoid(edge)
        return torch.sigmoid(points), torch.sigmoid(key_points), torch.sigmoid(edge)

class DinkNet50(nn.Module):
    def __init__(self, num_classes=1):
        super(DinkNet50, self).__init__()

        filters = [256, 512, 1024, 2048]
        resnet = models.resnet50(pretrained=True)
        self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        self.dblock = Dblock_more_dilate(2048)

        self.decoder4 = DecoderBlock(filters[3], filters[2])
        self.decoder3 = DecoderBlock(filters[2], filters[1])
        self.decoder2 = DecoderBlock(filters[1], filters[0])
        self.decoder1 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.finalrelu1 = nonlinearity
        self.finalconv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalrelu2 = nonlinearity
        self.finalconv3 = nn.Conv2d(32, num_classes, 3, padding=1)

    def forward(self, x):
        # Encoder
        x = self.firstconv(x)
        x = self.firstbn(x)
        x = self.firstrelu(x)
        x = self.firstmaxpool(x)
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        # Center
        e4 = self.dblock(e4)

        # Decoder
        d4 = self.decoder4(e4) + e3
        d3 = self.decoder3(d4) + e2
        d2 = self.decoder2(d3) + e1
        d1 = self.decoder1(d2)
        out = self.finaldeconv1(d1)
        out = self.finalrelu1(out)
        out = self.finalconv2(out)
        out = self.finalrelu2(out)
        out = self.finalconv3(out)

        return F.sigmoid(out)
    
class DinkNet101(nn.Module):
    def __init__(self, num_classes=1):
        super(DinkNet101, self).__init__()

        filters = [256, 512, 1024, 2048]
        resnet = models.resnet101(pretrained=True)
        self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        self.dblock = Dblock_more_dilate(2048)

        self.decoder4 = DecoderBlock(filters[3], filters[2])
        self.decoder3 = DecoderBlock(filters[2], filters[1])
        self.decoder2 = DecoderBlock(filters[1], filters[0])
        self.decoder1 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.finalrelu1 = nonlinearity
        self.finalconv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalrelu2 = nonlinearity
        self.finalconv3 = nn.Conv2d(32, num_classes, 3, padding=1)

    def forward(self, x):
        # Encoder
        x = self.firstconv(x)
        x = self.firstbn(x)
        x = self.firstrelu(x)
        x = self.firstmaxpool(x)
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        # Center
        e4 = self.dblock(e4)

        # Decoder
        d4 = self.decoder4(e4) + e3
        d3 = self.decoder3(d4) + e2
        d2 = self.decoder2(d3) + e1
        d1 = self.decoder1(d2)
        out = self.finaldeconv1(d1)
        out = self.finalrelu1(out)
        out = self.finalconv2(out)
        out = self.finalrelu2(out)
        out = self.finalconv3(out)

        return F.sigmoid(out)

class LinkNet34(nn.Module):
    def __init__(self, num_classes=1):
        super(LinkNet34, self).__init__()

        filters = [64, 128, 256, 512]
        resnet = models.resnet34(pretrained=True)
        self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        # points
        self.decoder4_1 = DecoderBlock(filters[3], filters[2])
        self.decoder3_1 = DecoderBlock(filters[2], filters[1])
        self.decoder2_1 = DecoderBlock(filters[1], filters[0])
        self.decoder1_1 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1_1 = nn.ConvTranspose2d(filters[0], 32, 3, stride=2)
        self.finalrelu1_1 = nonlinearity
        self.finalconv2_1 = nn.Conv2d(32, 32, 3)
        self.finalrelu2_1 = nonlinearity
        self.finalconv3_1 = nn.Conv2d(32, num_classes, 2, padding=1)

        # key points
        self.decoder4_2 = DecoderBlock(filters[3], filters[2])
        self.decoder3_2 = DecoderBlock(filters[2], filters[1])
        self.decoder2_2 = DecoderBlock(filters[1], filters[0])
        self.decoder1_2 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1_2 = nn.ConvTranspose2d(filters[0], 32, 3, stride=2)
        self.finalrelu1_2 = nonlinearity
        self.finalconv2_2 = nn.Conv2d(32, 32, 3)
        self.finalrelu2_2 = nonlinearity
        self.finalconv3_2 = nn.Conv2d(32, num_classes, 2, padding=1)

    def forward(self, x):
        # Encoder
        x = self.firstconv(x)
        x = self.firstbn(x)
        x = self.firstrelu(x)
        x = self.firstmaxpool(x)
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        # points Decoder
        d4 = self.decoder4_1(e4) + e3
        d3 = self.decoder3_1(d4) + e2
        d2 = self.decoder2_1(d3) + e1
        d1 = self.decoder1_1(d2)
        out = self.finaldeconv1_1(d1)
        out = self.finalrelu1_1(out)
        out = self.finalconv2_1(out)
        out = self.finalrelu2_1(out)
        points = self.finalconv3_1(out)

        # key points Decoder
        d4 = self.decoder4_2(e4) + e3
        d3 = self.decoder3_2(d4) + e2
        d2 = self.decoder2_2(d3) + e1
        d1 = self.decoder1_2(d2)
        out = self.finaldeconv1_2(d1)
        out = self.finalrelu1_2(out)
        out = self.finalconv2_2(out)
        out = self.finalrelu2_2(out)
        key_points = self.finalconv3_2(out)

        return F.sigmoid(points), F.sigmoid(key_points)

if __name__ == '__main__':
    x = torch.rand([1, 3, 512, 512])
    model = DinkNet34_all(1)
    points, key_points, edge = model(x)
    print(points.shape)
    print(key_points.shape)
    print(edge.shape)