# models/style_encoder.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class StyleEncoder(nn.Module):
    """
    Style Encoder: Extracts vocal style from speaker B
    
    Architecture:
    - CNN layers with residual connections
    - Global pooling to get fixed-size style vector
    
    Input: mel-spectrogram from speaker B (batch, n_mels, time)
    Output: style embedding (batch, style_dim)
    """
    
    def __init__(self,
                 input_dim=80,           # n_mels
                 style_dim=256,          # style embedding dimension
                 hidden_dims=[128, 256, 512],  # CNN channel progression
                 kernel_size=5,
                 dropout=0.1,
                 use_instance_norm=True):
        
        super().__init__()
        
        self.input_dim = input_dim
        self.style_dim = style_dim
        
        # Build CNN layers
        layers = []
        in_channels = input_dim
        
        for i, out_channels in enumerate(hidden_dims):
            # Convolutional block
            layers.append(
                ResidualBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=2 if i > 0 else 1,  # Downsample after first layer
                    dropout=dropout,
                    use_instance_norm=use_instance_norm
                )
            )
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*layers)
        
        # Global pooling
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        
        # Final projection to style dimension
        # Concatenate avg and max pooling
        self.style_projection = nn.Sequential(
            nn.Linear(hidden_dims[-1] * 2, style_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(style_dim, style_dim)
        )
    
    def forward(self, mel_spec):
        """
        Args:
            mel_spec: (batch, n_mels, time)
            
        Returns:
            style_embedding: (batch, style_dim)
        """
        # Transpose for conv1d: (batch, n_mels, time)
        x = mel_spec
        
        # Apply conv layers
        x = self.conv_layers(x)  # (batch, hidden_dims[-1], time')
        
        # Global pooling
        avg_pool = self.global_avg_pool(x).squeeze(-1)  # (batch, hidden_dims[-1])
        max_pool = self.global_max_pool(x).squeeze(-1)  # (batch, hidden_dims[-1])
        
        # Concatenate
        pooled = torch.cat([avg_pool, max_pool], dim=1)  # (batch, hidden_dims[-1] * 2)
        
        # Project to style dimension
        style_embedding = self.style_projection(pooled)  # (batch, style_dim)
        
        return style_embedding

class ResidualBlock(nn.Module):
    """
    Residual block for style encoder
    """
    
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=5,
                 stride=1,
                 dropout=0.1,
                 use_instance_norm=True):
        
        super().__init__()
        
        padding = kernel_size // 2
        
        # Normalization
        if use_instance_norm:
            norm_layer = nn.InstanceNorm1d
        else:
            norm_layer = nn.BatchNorm1d
        
        # Main path
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        self.norm1 = norm_layer(out_channels)
        
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding
        )
        self.norm2 = norm_layer(out_channels)
        
        self.dropout = nn.Dropout(dropout)
        
        # Residual connection
        if stride != 1 or in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                norm_layer(out_channels)
            )
        else:
            self.residual = nn.Identity()
    
    def forward(self, x):
        """
        Args:
            x: (batch, in_channels, time)
        """
        residual = self.residual(x)
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        out = out + residual
        out = F.relu(out)
        
        return out

class PretrainedStyleEncoder(nn.Module):
    """
    Alternative: Use pretrained speaker encoder (e.g., from Resemblyzer)
    This can provide better speaker embeddings
    """
    
    def __init__(self, style_dim=256):
        super().__init__()
        
        # In practice, you would load a pretrained model here
        # For now, we'll use a placeholder
        self.encoder = StyleEncoder(style_dim=style_dim)
        
        # Or load Resemblyzer
        # from resemblyzer import VoiceEncoder
        # self.encoder = VoiceEncoder()
    
    def forward(self, mel_spec):
        return self.encoder(mel_spec)

# Test the model
if __name__ == "__main__":
    # Create model
    model = StyleEncoder(
        input_dim=80,
        style_dim=256,
        hidden_dims=[128, 256, 512]
    )
    
    # Test input
    batch_size = 4
    n_mels = 80
    time_steps = 100
    
    mel_spec = torch.randn(batch_size, n_mels, time_steps)
    
    # Forward pass
    style_embedding = model(mel_spec)
    
    print(f"Input shape: {mel_spec.shape}")
    print(f"Output shape: {style_embedding.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Expected output: (4, 256)