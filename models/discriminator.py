# models/discriminator.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class Discriminator(nn.Module):
    """
    Multi-scale Discriminator for voice conversion
    
    Checks whether generated mel-spectrogram is realistic
    Uses multiple discriminators at different scales
    
    Input: mel-spectrogram (batch, n_mels, time)
    Output: list of predictions [real/fake scores at different scales]
    """
    
    def __init__(self,
                 input_dim=80,
                 num_scales=3,
                 base_channels=64,
                 max_channels=512):
        
        super().__init__()
        
        # Create discriminators at different scales
        self.discriminators = nn.ModuleList([
            ScaleDiscriminator(input_dim, base_channels, max_channels)
            for _ in range(num_scales)
        ])
        
        # Downsampling for multi-scale
        self.downsample = nn.AvgPool1d(kernel_size=4, stride=2, padding=1)
    
    def forward(self, x):
        """
        Args:
            x: (batch, n_mels, time)
            
        Returns:
            outputs: list of discriminator outputs at different scales
            features: list of intermediate features (for feature matching loss)
        """
        outputs = []
        features = []
        
        for i, disc in enumerate(self.discriminators):
            if i > 0:
                # Downsample for next scale
                x = self.downsample(x)
            
            out, feat = disc(x)
            outputs.append(out)
            features.append(feat)
        
        return outputs, features

class ScaleDiscriminator(nn.Module):
    """
    Single-scale discriminator
    """
    
    def __init__(self,
                 input_dim=80,
                 base_channels=64,
                 max_channels=512,
                 num_layers=4):
        
        super().__init__()
        
        layers = []
        in_channels = input_dim
        
        for i in range(num_layers):
            out_channels = min(base_channels * (2 ** i), max_channels)
            
            layers.append(
                DiscriminatorBlock(
                    in_channels,
                    out_channels,
                    stride=2 if i < num_layers - 1 else 1,
                    kernel_size=5
                )
            )
            in_channels = out_channels
        
        self.layers = nn.ModuleList(layers)
        
        # Final classification layer
        self.final = nn.Conv1d(in_channels, 1, kernel_size=3, padding=1)
    
    def forward(self, x):
        """
        Args:
            x: (batch, n_mels, time)
            
        Returns:
            output: (batch, 1, time') - real/fake scores
            features: list of intermediate features
        """
        features = []
        
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        
        output = self.final(x)
        
        return output, features

class DiscriminatorBlock(nn.Module):
    """
    Discriminator convolutional block
    """
    
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=5,
                 stride=2):
        
        super().__init__()
        
        padding = kernel_size // 2
        
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        
        # Use spectral normalization for stability
        self.conv = nn.utils.spectral_norm(self.conv)
        
        self.activation = nn.LeakyReLU(0.2)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.activation(x)
        return x

class PatchDiscriminator(nn.Module):
    """
    Alternative: PatchGAN discriminator
    Classifies whether each patch of the input is real or fake
    """
    
    def __init__(self,
                 input_dim=80,
                 num_layers=3,
                 base_channels=64):
        
        super().__init__()
        
        layers = []
        in_channels = input_dim
        
        for i in range(num_layers):
            out_channels = base_channels * min(2 ** i, 8)
            stride = 2 if i < num_layers - 1 else 1
            
            layers.extend([
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=stride,
                    padding=1
                ),
                nn.InstanceNorm1d(out_channels),
                nn.LeakyReLU(0.2)
            ])
            
            in_channels = out_channels
        
        # Final layer
        layers.append(
            nn.Conv1d(in_channels, 1, kernel_size=4, padding=1)
        )
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (batch, n_mels, time)
            
        Returns:
            output: (batch, 1, time') - patch-wise real/fake scores
        """
        return self.model(x)

# Test the model
if __name__ == "__main__":
    # Create multi-scale discriminator
    model = Discriminator(
        input_dim=80,
        num_scales=3,
        base_channels=64
    )
    
    # Test input
    batch_size = 4
    n_mels = 80
    time_steps = 100
    
    mel_spec = torch.randn(batch_size, n_mels, time_steps)
    
    # Forward pass
    outputs, features = model(mel_spec)
    
    print(f"Input shape: {mel_spec.shape}")
    print(f"Number of scales: {len(outputs)}")
    
    for i, (out, feat) in enumerate(zip(outputs, features)):
        print(f"\nScale {i}:")
        print(f"  Output shape: {out.shape}")
        print(f"  Number of feature maps: {len(feat)}")
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")