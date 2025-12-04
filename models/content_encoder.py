# models/content_encoder.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return x

class ContentEncoder(nn.Module):
    """
    Content Encoder: Extracts linguistic content from speaker A
    
    Architecture:
    1. CNN layers to extract local features
    2. Transformer layers to capture long-range dependencies
    
    Input: mel-spectrogram (batch, n_mels, time)
    Output: content features (batch, time, content_dim)
    """
    
    def __init__(self,
                 input_dim=80,           # n_mels
                 content_dim=256,        # content embedding dimension
                 hidden_dim=512,         # CNN hidden dimension
                 num_conv_layers=3,      # number of CNN layers
                 num_transformer_layers=4,  # number of transformer layers
                 num_heads=8,            # attention heads
                 dropout=0.1):
        
        super().__init__()
        
        self.input_dim = input_dim
        self.content_dim = content_dim
        
        # ==== CNN Layers ====
        # Extract local acoustic features
        conv_layers = []
        in_channels = 1
        
        for i in range(num_conv_layers):
            out_channels = hidden_dim if i == 0 else hidden_dim
            
            conv_layers.extend([
                nn.Conv1d(
                    in_channels if i == 0 else hidden_dim,
                    hidden_dim,
                    kernel_size=5,
                    stride=1,
                    padding=2
                ),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
        
        self.conv_layers = nn.Sequential(*conv_layers)
        
        # Project mel-spectrogram dimensions
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # ==== Transformer Layers ====
        # Capture long-range dependencies
        self.pos_encoding = PositionalEncoding(hidden_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_transformer_layers
        )
        
        # Output projection to content dimension
        self.output_projection = nn.Linear(hidden_dim, content_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, mel_spec, mask=None):
        """
        Args:
            mel_spec: (batch, n_mels, time)
            mask: optional padding mask (batch, time)
            
        Returns:
            content_features: (batch, time, content_dim)
        """
        batch_size = mel_spec.size(0)
        
        # Transpose for linear layer: (batch, time, n_mels)
        x = mel_spec.transpose(1, 2)
        
        # Project input dimension
        x = self.input_projection(x)  # (batch, time, hidden_dim)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply transformer
        # Create attention mask if needed
        attn_mask = None
        if mask is not None:
            # mask: (batch, time) -> attention mask for transformer
            attn_mask = mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, time)
            attn_mask = attn_mask.expand(-1, -1, mask.size(1), -1)
            attn_mask = ~attn_mask.bool()
        
        x = self.transformer(x, mask=attn_mask)  # (batch, time, hidden_dim)
        
        # Project to content dimension
        content_features = self.output_projection(x)  # (batch, time, content_dim)
        
        return content_features

# Test the model
if __name__ == "__main__":
    # Create model
    model = ContentEncoder(
        input_dim=80,
        content_dim=256,
        hidden_dim=512,
        num_conv_layers=3,
        num_transformer_layers=4
    )
    
    # Test input
    batch_size = 4
    n_mels = 80
    time_steps = 100
    
    mel_spec = torch.randn(batch_size, n_mels, time_steps)
    
    # Forward pass
    content_features = model(mel_spec)
    
    print(f"Input shape: {mel_spec.shape}")
    print(f"Output shape: {content_features.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Expected output: (4, 100, 256)