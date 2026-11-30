"""
DualResNet18: one shared model, two inputs (image, month), two outputs (age, antler).

THIS FILE IS FOR YOU TO IMPLEMENT. Everything else in models/dual_resnet18/
codes against the interface below, so keep the names, arguments and return types.
Run tests/test_dual_resnet18.py when you are done; it should pass.

Before starting, look at the existing ResNet18 code in this repo. You can reuse
how it loads the backbone.
"""
import torch
import torch.nn as nn
import torchvision
from torchvision.models import resnet18, ResNet18_Weights


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1) 
        self.bnorm1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bnorm2 = nn.BatchNorm2d(out_channels)

        # If dimensions are not compatible for skip connection, pass it through a convolution for channel resize 
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        else: # Else use identity function (input itself)
            self.shortcut = nn.Identity()

        self.relu2 = nn.ReLU(inplace=True) # Second relu just for clarity on architecture; comes after skip connection in forward

    def forward(self, x):
        out = self.relu1(self.bnorm1(self.conv1(x)))    # First round of 3x3 convolution + batch normalization + relu
        out = self.bnorm2(self.conv2(out))              # Second round of 3x3 convolution + batch norm
        out = out + self.shortcut(x)                    # Apply skip connection before relu
        return self.relu2(out)                          # ReLU


class ResNet18BackBone(nn.Module):
    def __init__(self):
        super().__init__()    

        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False), # padding prevents kernel from shrinking size at edges
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_block_group(64, 64, num_blocks=2, stride=1)
        self.layer2 = self._make_block_group(64, 128, num_blocks=2, stride=2)
        self.layer3 = self._make_block_group(128, 256, num_blocks=2, stride=2)
        self.layer4 = self._make_block_group(256, 512, num_blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        x = torch.flatten(x,1)
        return x                    # No fully connected layer, due to dual heads. Size = (B, 512)

    def _make_block_group(self, in_channels, out_channels, num_blocks, stride):
        blocks = [BasicBlock(in_channels, out_channels, stride)]            # first block except for layer 1 will be resized with projection convolution
        for _ in range (num_blocks-1):                                      # Could technically just do list of 2 instead of looping, but making it dynamic makes it upgradabe to ResNet34+
            blocks.append(BasicBlock(out_channels, out_channels, stride=1)) # no size mismatch
        return nn.Sequential(*blocks)

"""
The above was a manual implementation of ResNet18 backbone without the fully connected layer, which
woud have been added in the dualresnet18. But, since we are loading a pre-trained model that needs
the layers to be named exactly, the above is left as a learning exercise vs used in the training.
Just the below is what is going to be used.
"""

class DualResNet18(nn.Module):
    def __init__(self, n_age=2, n_antler=2, month_dim=2, month_hidden=16, pretrained=True):
        super().__init__()

        
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None 
        self.backbone = resnet18(weights=weights)
        self.month_mlp = nn.Sequential(nn.Linear(month_dim, month_hidden), nn.ReLU())

        self.img_dim = self.backbone.fc.in_features 
        self.combined_dim = self.img_dim + month_hidden
        self.backbone.fc = nn.Identity() # Replaces the default fully connected layer with the identity function (the input before the fc operation).

        self.age_head = nn.Linear(self.combined_dim, n_age)
        self.antler_head = nn.Linear(self.combined_dim, n_antler)


    def forward(self, image, month):
        img_features = self.backbone(image)
        month_features = self.month_mlp(month)

        combined_vector = torch.cat([img_features, month_features], dim=1) # 512 + 16 = 528

        age_logits = self.age_head(combined_vector) # Output of fc for age. Logits != probabilities. Its a format pytorch expects for loss
        antler_logits = self.antler_head(combined_vector) 

        return(age_logits, antler_logits)


    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False # freeze backbone layers


    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True # unfreeze backbone layers
