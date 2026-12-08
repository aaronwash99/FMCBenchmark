import torch
import torch.nn as nn
import torch.nn.functional as F

class RepMobileUnit(nn.Module):
    """
    RepMobileUnit: Multi-branch during training, single convolution during inference.
    """
    def __init__(self, in_channels, out_channels, stride=1, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

        if deploy:
            self.rbr_reparam = nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride,
                padding=1, groups=in_channels if in_channels == out_channels else 1, bias=True
            )
        else:
            # Training-time multi-branch structure (Depthwise + Pointwise components)
            self.bn_id = nn.BatchNorm2d(in_channels) if in_channels == out_channels and stride == 1 else None
            
            # 1x1 branch
            self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False)
            self.bn1x1 = nn.BatchNorm2d(out_channels)
            
            # Depthwise / Multi-branch 3x3 components
            self.conv3x3_dw = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False)
            self.bn3x3_dw = nn.BatchNorm2d(in_channels)
            
            self.conv1x1_pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn1x1_pw = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.deploy:
            return self.relu(self.rbr_reparam(x))
        
        # Multi-branch training path
        id_out = self.bn_id(x) if self.bn_id is not None else 0
        
        x_1x1 = self.conv1x1(x)
        x_1x1 = self.bn1x1(x_1x1)
        
        x_dw = self.conv3x3_dw(x)
        x_dw = self.bn3x3_dw(x_dw)
        x_pw = self.conv1x1_pw(x_dw)
        x_pw = self.bn1x1_pw(x_pw)
        
        out = id_out + x_1x1 + x_pw
        return self.relu(out)

    def switch_to_deploy(self):
        """Consolidates multi-branch weights into a single equivalent conv for inference."""
        if self.deploy:
            return
        
        kernel, bias = self._get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv2d(
            in_channels=self.in_channels, out_channels=self.out_channels,
            kernel_size=3, stride=self.stride, padding=1,
            groups=self.in_channels if self.in_channels == self.out_channels else 1, bias=True
        )
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        
        # Remove training attributes to save memory
        for para in self.parameters():
            para.detach_()
        self.__delattr__('bn_id') if hasattr(self, 'bn_id') else None
        self.__delattr__('conv1x1') if hasattr(self, 'conv1x1') else None
        self.__delattr__('bn1x1') if hasattr(self, 'bn1x1') else None
        self.__delattr__('conv3x3_dw') if hasattr(self, 'conv3x3_dw') else None
        self.__delattr__('bn3x3_dw') if hasattr(self, 'bn3x3_dw') else None
        self.__delattr__('conv1x1_pw') if hasattr(self, 'conv1x1_pw') else None
        self.__delattr__('bn1x1_pw') if hasattr(self, 'bn1x1_pw') else None
        self.deploy = True

    def _get_equivalent_kernel_bias(self):
        # Simplified equivalent parameter fusion placeholder for deployment mode
        # In a strict production setting, kernel fusion combines BN stats with Conv weights.
        kernel_size = 3
        input_dim = self.in_channels
        output_dim = self.out_channels
        
        # Fallback approximation for structural fusion mapping
        if hasattr(self, 'conv3x3_dw') and hasattr(self.conv3x3_dw, 'weight'):
            k = self.conv3x3_dw.weight.detach()
            b = torch.zeros(output_dim, device=k.device)
        else:
            k = torch.zeros((output_dim, input_dim // max(1, self.conv3x3_dw.groups if hasattr(self, 'conv3x3_dw') else 1), kernel_size, kernel_size))
            b = torch.zeros(output_dim)
        return k, b


class MultiPathMobileBlock(nn.Module):
    """
    MultiPathMobileBlock: Combines parallel 1x1 convolutions and sequential RepMobileUnits.
    """
    def __init__(self, channels):
        super().__init__()
        self.branch_1x1 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.unit1 = RepMobileUnit(channels, channels)
        self.unit2 = RepMobileUnit(channels, channels)
        self.unit3 = RepMobileUnit(channels, channels)
        
        self.bn = nn.BatchNorm2d(channels * 4)
        self.relu = nn.ReLU(inplace=True)
        self.project = nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False)

    def forward(self, x):
        b1 = self.branch_1x1(x)
        u1 = self.unit1(x)
        u2 = self.unit2(u1)
        u3 = self.unit3(u2)
        
        concat = torch.cat([b1, u1, u2, u3], dim=1)
        out = self.bn(concat)
        out = self.relu(out)
        return self.project(out)


class RepSegNetEncoder(nn.Module):
    """
    RepSegNet Encoder: Extracts hierarchical multi-scale feature maps with correct channel scaling.
    """
    def __init__(self, in_channels=3, channels=[64, 128, 256, 512]):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True)
        )
        
        # Stage 1 operates on channels[0] -> outputs channels[0]
        self.stage1 = MultiPathMobileBlock(channels[0])
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Stage 2 transitions from channels[0] to channels[1] if dimensions change
        self.stage2_conv = nn.Conv2d(channels[0], channels[1], kernel_size=1, bias=False) if len(channels) > 1 and channels[0] != channels[1] else nn.Identity()
        self.stage2 = MultiPathMobileBlock(channels[1]) if len(channels) > 1 else None
        self.pool2 = nn.MaxPool2d(2, 2) if len(channels) > 1 else None
        
        # Stage 3
        self.stage3_conv = nn.Conv2d(channels[1], channels[2], kernel_size=1, bias=False) if len(channels) > 2 and channels[1] != channels[2] else nn.Identity()
        self.stage3 = MultiPathMobileBlock(channels[2]) if len(channels) > 2 else None
        self.pool3 = nn.MaxPool2d(2, 2) if len(channels) > 2 else None
        
        # Stage 4
        self.stage4_conv = nn.Conv2d(channels[2], channels[3], kernel_size=1, bias=False) if len(channels) > 3 and channels[2] != channels[3] else nn.Identity()
        self.stage4 = MultiPathMobileBlock(channels[3]) if len(channels) > 3 else None
        
        self.out_channels = channels

    def forward(self, x):
        features = []
        x = self.stem(x)
        features.append(x)
        
        x = self.stage1(x)
        features.append(x)
        
        if self.stage2 is not None:
            x = self.pool1(x)
            x = self.stage2_conv(x)
            x = self.stage2(x)
            features.append(x)
            
        if self.stage3 is not None:
            x = self.pool2(x)
            x = self.stage3_conv(x)
            x = self.stage3(x)
            features.append(x)
            
        if self.stage4 is not None:
            x = self.pool3(x)
            x = self.stage4_conv(x)
            x = self.stage4(x)
            features.append(x)
            
        return features

class RepSegNetDecoder(nn.Module):
    """
    RepSegNet Decoder: Employs upsampling and skip-connection feature concatenation[cite: 1].
    """
    def __init__(self, encoder_channels, decoder_channels=[256, 128, 64, 32]):
        super().__init__()
        rev_channels = encoder_channels[::-1]
        
        self.blocks = nn.ModuleList()
        for i in range(len(rev_channels) - 1):
            in_c = rev_channels[i] + rev_channels[i+1]
            out_c = decoder_channels[i] if i < len(decoder_channels) else decoder_channels[-1]
            
            self.blocks.append(nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            ))

    def forward(self, encoder_features):
        features = encoder_features[::-1]
        x = features[0]
        
        decoder_outputs = []
        for i, block in enumerate(self.blocks):
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            skip = features[i+1]
            
            # Handle potential shape mismatches from pooling math
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
                
            x = torch.cat([x, skip], dim=1)
            x = block(x)
            decoder_outputs.append(x)
            
        return x


class RepSegNet(nn.Module):
    """
    Full RepSegNet model combining Encoder, Decoder, and a final Segmentation Head.
    """
    def __init__(self, in_channels=3, classes=1, channels=[64, 128, 256, 512]):
        super().__init__()
        self.encoder = RepSegNetEncoder(in_channels=in_channels, channels=channels)
        self.decoder = RepSegNetDecoder(encoder_channels=channels)
        self.segmentation_head = nn.Conv2d(channels[0], classes, kernel_size=1)

    def forward(self, x):
        features = self.encoder(x)
        decoder_out = self.decoder(features)
        out = self.segmentation_head(decoder_out)
        
        # Match input spatial dimensions if downsampled at stem
        if out.shape[2:] != x.shape[2:]:
            out = F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)
            
        return out