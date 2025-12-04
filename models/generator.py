# models/generator.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class Generator(nn.Module):
    """
    Generator: Combines content from A and style from B
    
    Architecture:
    1. Take content features from Content Encoder
    2. Take style embedding from Style Encoder
    3. Use AdaIN (Adaptive Instance Normalization) to inject style
    4. Decode to mel-spectrogram
    
    Input:
        - content_features: (batch, time, content_dim)
        - style_embedding: (batch, style_dim)
    Output:
        - generated_mel: (batch, n_mels, time)
    """
    
    def __init__(self,
                 content_dim=256,
                 style_dim=256,
                 output_dim=80,        # n_mels
                 hidden_dim=512,
                 num_layers=6,
                 dropout=0.1):
        
        super().__init__()
        
        self.content_dim = content_dim
        self.style_dim = style_dim
        self.output_dim = output_dim
        
        # ==== Content Processing ====
        # Project content to hidden dimension
        self.content_proj = nn.Linear(content_dim, hidden_dim)
        
        # ==== Style Processing ====
        # Process style embedding
        self.style_proj = nn.Sequential(
            nn.Linear(style_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # ==== Decoder Blocks with AdaIN ====
        self.decoder_blocks = nn.ModuleList([
            AdaINResBlock(hidden_dim, hidden_dim, style_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # ==== Upsampling Layers ====
        # Upsample to reconstruct mel-spectrogram
        self.upsample_layers = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim, hidden_dim // 2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm1d(hidden_dim // 2),
            nn.ReLU(),
            
            nn.ConvTranspose1d(hidden_dim // 2, hidden_dim // 4, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm1d(hidden_dim // 4),
            nn.ReLU(),
        )
        
        # ==== Output Layer ====
        self.output_conv = nn.Sequential(
            nn.Conv1d(hidden_dim // 4, output_dim, kernel_size=7, padding=3),
            nn.Tanh()  # Output in [-1, 1]
        )
    
    def forward(self, content_features, style_embedding):
        """
        Args:
            content_features: (batch, time, content_dim)
            style_embedding: (batch, style_dim)
            
        Returns:
            generated_mel: (batch, n_mels, time)
        """
        batch_size = content_features.size(0)
        
        # Project content
        x = self.content_proj(content_features)  # (batch, time, hidden_dim)
        
        # Transpose for conv1d: (batch, hidden_dim, time)
        x = x.transpose(1, 2)
        
        # Apply decoder blocks with style injection
        for block in self.decoder_blocks:
            x = block(x, style_embedding)
        
        # Upsample (if needed, depending on your architecture)
        # x = self.upsample_layers(x)
        
        # Generate output mel-spectrogram
        generated_mel = self.output_conv(x)  # (batch, n_mels, time)
        
        return generated_mel

class AdaINResBlock(nn.Module):
    """
    Residual block with Adaptive Instance Normalization (AdaIN)
    AdaIN allows style embedding to modulate the content features
    """
    
    def __init__(self, in_channels, out_channels, style_dim, dropout=0.1):
        super().__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        
        # AdaIN parameters (scale and bias) predicted from style
        self.style_scale_shift1 = nn.Linear(style_dim, out_channels * 2)
        self.style_scale_shift2 = nn.Linear(style_dim, out_channels * 2)
        
        # Instance normalization (without affine parameters, will use AdaIN)
        self.norm1 = nn.InstanceNorm1d(out_channels, affine=False)
        self.norm2 = nn.InstanceNorm1d(out_channels, affine=False)
        
        self.dropout = nn.Dropout(dropout)
        
        # Residual connection
        if in_channels != out_channels:
            self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual = nn.Identity()
    
    def forward(self, x, style_embedding):
        """
        Args:
            x: (batch, in_channels, time)
            style_embedding: (batch, style_dim)
        """
        residual = self.residual(x)
        
        # First conv + AdaIN
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.apply_adain(out, style_embedding, self.style_scale_shift1)
        out = F.relu(out)
        out = self.dropout(out)
        
        # Second conv + AdaIN
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.apply_adain(out, style_embedding, self.style_scale_shift2)
        
        # Add residual
        out = out + residual
        out = F.relu(out)
        
        return out
    
    def apply_adain(self, x, style_embedding, style_proj):
        """
        Apply Adaptive Instance Normalization
        
        Args:
            x: (batch, channels, time)
            style_embedding: (batch, style_dim)
            style_proj: linear layer to predict scale and shift
        """
        # Predict scale and shift from style
        style_params = style_proj(style_embedding)  # (batch, channels * 2)
        scale, shift = style_params.chunk(2, dim=1)  # Each: (batch, channels)
        
        # Reshape for broadcasting: (batch, channels, 1)
        scale = scale.unsqueeze(-1)
        shift = shift.unsqueeze(-1)
        
        # Apply AdaIN: scale * normalized_x + shift
        return scale * x + shift

# Test the model
if __name__ == "__main__":
    # Create model
    model = Generator(
        content_dim=256,
        style_dim=256,
        output_dim=80,
        hidden_dim=512,
        num_layers=6
    )
    
    # Test inputs
    batch_size = 4
    time_steps = 100
    content_dim = 256
    style_dim = 256
    
    content_features = torch.randn(batch_size, time_steps, content_dim)
    style_embedding = torch.randn(batch_size, style_dim)
    
    # Forward pass
    generated_mel = model(content_features, style_embedding)
    
    print(f"Content features shape: {content_features.shape}")
    print(f"Style embedding shape: {style_embedding.shape}")
    print(f"Generated mel shape: {generated_mel.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Expected output: (4, 80, 100)