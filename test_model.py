import models
import torch

def test_CNN_Advanced():
    input_dim = (1, 128, 126) # Mel Features Extracted
    output_dim = 4 # Number of classes
    
    model = models.CNN_Advanced(input_dim, output_dim)
    
    # Check that the model has the correct structure
    layers_features = list(list(model.children())[0])
    layers_classifier = list(list(model.children())[1])
    
    # Checking the number of layers in each block
    assert len(layers_features) == 6, f"Expected 6 layers, got {len(layers_features)}"
    assert len(layers_classifier) == 4, f"Expected 4 layers, got {len(layers_classifier)}"

    # Checking that the number of output channels of the first and fourth conv layer
    assert layers_features[0].out_channels == 4, f"First layer should output 4 channels, got {layers_features[0].out_channels}"
    assert layers_features[3].out_channels == 4, f"Fourth layer should output 4 channels, got {layers_features[3].out_channels}"

    # Checking that the third and sixth layers are MaxPool2d with kernel size 8
    assert isinstance(layers_features[2], torch.nn.MaxPool2d), f"Third layer should be MaxPool2d, got {type(layers_features[2])}"
    assert layers_features[2].kernel_size == 8, f"Third layer should have kernel size 8, got {layers_features[2].kernel_size}"
    assert isinstance(layers_features[5], torch.nn.MaxPool2d), f"Sixth layer should be MaxPool2d, got {type(layers_features[5])}"
    assert layers_features[5].kernel_size == 8, f"Sixth layer should have kernel size 8, got {layers_features[5].kernel_size}"

    # Checking that the second layer is a linear layers with 16 output features
    assert isinstance(layers_classifier[1], torch.nn.Linear), f"Second layer should be Linear, got {type(layers_classifier[1])}"
    assert layers_classifier[1].out_features == 16, f"Second layer should have 16 output features, got {layers_classifier[1].out_features}"

