import torch.nn as nn
import torch
 
class CNN_Baseline(nn.Module):
    """A simple CNN for 2D Mel Spectrogram classification."""
 
    def __init__(self, input_shape, output_dim):
        super(CNN_Baseline, self).__init__()
        C, H, W = input_shape
 
        self.features = nn.Sequential(
            nn.Conv2d(C, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(64),
        )
 
        # Compute flattened size after conv blocks
        dummy = torch.zeros(1, C, H, W)
        flat_dim = self.features(dummy).numel()
 
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, output_dim),
        )
 
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
 
 
class CNN_Advanced(nn.Module):
    """A more advanced CNN for 2D Mel Spectrogram classification."""
 
    def __init__(self, input_shape, output_dim):
        super(CNN_Advanced, self).__init__()
        C, H, W = input_shape
 
        ### <--- START OF YOUR CODE
 
        self.features = nn.Sequential(
            nn.Conv2d(C, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(8),
            nn.Conv2d(4, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(8),
        )
 
        # Compute flattened size after conv blocks
        dummy = torch.zeros(1, C, H, W)
        flat_dim = self.features(dummy).numel()
 
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 16),
            nn.ReLU(),
            nn.Linear(16, output_dim),
        )
 
        ### END OF YOUR CODE --->
 
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
 
 
def loss(device):
    """ Returns the loss function for the baseline MLP model.
    """
    loss = nn.CrossEntropyLoss()
    return loss