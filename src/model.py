import torch
import torch.nn as nn

class TinyGenreCNN(nn.Module):
    def __init__(self):
        super(TinyGenreCNN, self).__init__()
        
        # Block 1: Looks for low-level features (e.g., sharp percussive hits)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        
        # Block 2: Looks for higher-level textures (e.g., harmonic banding)
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        
        # The Funnel: Averages out the remaining time/frequency data into a single point per filter
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # The Classifier: Maps the 32 features to your 10 genres
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Dropout(0.5), # Drops 50% of connections to prevent memorizing the data
            nn.Linear(64, 10) 
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x