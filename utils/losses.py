# utils/losses.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class VoiceConversionLoss(nn.Module):
    """
    Combined loss for voice conversion training
    
    Includes:
    1. Reconstruction Loss (L1)
    2. Adversarial Loss (GAN)
    3. Feature Matching Loss
    4. Identity Loss
    5. Content Loss
    """
    
    def __init__(self,
                 lambda_recon=10.0,
                 lambda_adv=1.0,
                 lambda_fm=10.0,
                 lambda_identity=5.0,
                 lambda_content=1.0):
        
        super().__init__()
        
        self.lambda_recon = lambda_recon
        self.lambda_adv = lambda_adv
        self.lambda_fm = lambda_fm
        self.lambda_identity = lambda_identity
        self.lambda_content = lambda_content
        
        # Loss functions
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
    
    def reconstruction_loss(self, generated, target):
        """
        L1 loss between generated and target mel-spectrograms
        Ensures the generated mel is close to the target
        
        Args:
            generated: (batch, n_mels, time)
            target: (batch, n_mels, time)
        """
        return self.l1_loss(generated, target)
    
    def adversarial_loss_generator(self, disc_fake_outputs):
        """
        GAN loss for generator
        Generator wants discriminator to think fake is real
        
        Args:
            disc_fake_outputs: list of discriminator outputs for fake samples
        """
        loss = 0
        for disc_out in disc_fake_outputs:
            # Target is all ones (real)
            target = torch.ones_like(disc_out)
            loss += self.mse_loss(disc_out, target)
        
        return loss / len(disc_fake_outputs)
    
    def adversarial_loss_discriminator(self, disc_real_outputs, disc_fake_outputs):
        """
        GAN loss for discriminator
        Discriminator wants to classify real as real, fake as fake
        
        Args:
            disc_real_outputs: list of discriminator outputs for real samples
            disc_fake_outputs: list of discriminator outputs for fake samples
        """
        loss = 0
        
        # Real samples should be classified as real (1)
        for disc_out in disc_real_outputs:
            target = torch.ones_like(disc_out)
            loss += self.mse_loss(disc_out, target)
        
        # Fake samples should be classified as fake (0)
        for disc_out in disc_fake_outputs:
            target = torch.zeros_like(disc_out)
            loss += self.mse_loss(disc_out, target)
        
        return loss / (len(disc_real_outputs) + len(disc_fake_outputs))
    
    def feature_matching_loss(self, real_features, fake_features):
        """
        Feature matching loss
        Matches intermediate features from discriminator
        Helps generator produce more realistic features
        
        Args:
            real_features: list of feature maps from real samples
            fake_features: list of feature maps from fake samples
        """
        loss = 0
        count = 0
        
        for real_feats, fake_feats in zip(real_features, fake_features):
            for real_feat, fake_feat in zip(real_feats, fake_feats):
                loss += self.l1_loss(fake_feat, real_feat.detach())
                count += 1
        
        return loss / count if count > 0 else 0
    
    def identity_loss(self, generated, target_style_embedding, style_encoder):
        """
        Identity loss
        Ensures generated audio has the target speaker's style
        
        Args:
            generated: (batch, n_mels, time)
            target_style_embedding: (batch, style_dim)
            style_encoder: style encoder model
        """
        # Extract style from generated mel
        generated_style = style_encoder(generated)
        
        # Should match target style
        return self.mse_loss(generated_style, target_style_embedding)
    
    def content_loss(self, generated, source_content_features, content_encoder):
        """
        Content loss
        Ensures generated audio preserves the source content
        
        Args:
            generated: (batch, n_mels, time)
            source_content_features: (batch, time, content_dim)
            content_encoder: content encoder model
        """
        # Extract content from generated mel
        generated_content = content_encoder(generated)
        
        # Should match source content
        return self.l1_loss(generated_content, source_content_features)
    
    def compute_generator_loss(self,
                               generated,
                               target,
                               disc_fake_outputs,
                               real_features,
                               fake_features,
                               source_content_features,
                               target_style_embedding,
                               content_encoder,
                               style_encoder):
        """
        Compute total generator loss
        """
        losses = {}
        
        # Reconstruction loss
        losses['recon'] = self.reconstruction_loss(generated, target)
        
        # Adversarial loss
        losses['adv'] = self.adversarial_loss_generator(disc_fake_outputs)
        
        # Feature matching loss
        losses['fm'] = self.feature_matching_loss(real_features, fake_features)
        
        # Identity loss
        losses['identity'] = self.identity_loss(
            generated, target_style_embedding, style_encoder
        )
        
        # Content loss
        losses['content'] = self.content_loss(
            generated, source_content_features, content_encoder
        )
        
        # Total loss
        total_loss = (
            self.lambda_recon * losses['recon'] +
            self.lambda_adv * losses['adv'] +
            self.lambda_fm * losses['fm'] +
            self.lambda_identity * losses['identity'] +
            self.lambda_content * losses['content']
        )
        
        losses['total'] = total_loss
        
        return total_loss, losses
    
    def compute_discriminator_loss(self, disc_real_outputs, disc_fake_outputs):
        """
        Compute discriminator loss
        """
        loss = self.adversarial_loss_discriminator(disc_real_outputs, disc_fake_outputs)
        return loss

class SpectralConvergenceLoss(nn.Module):
    """
    Spectral convergence loss
    Additional metric for mel-spectrogram quality
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, generated, target):
        """
        Args:
            generated: (batch, n_mels, time)
            target: (batch, n_mels, time)
        """
        return torch.norm(target - generated, p='fro') / torch.norm(target, p='fro')

class LogSTFTMagnitudeLoss(nn.Module):
    """
    Log STFT magnitude loss
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, generated, target):
        """
        Args:
            generated: (batch, n_mels, time)
            target: (batch, n_mels, time)
        """
        log_gen = torch.log(torch.abs(generated) + 1e-5)
        log_tgt = torch.log(torch.abs(target) + 1e-5)
        
        return F.l1_loss(log_gen, log_tgt)

class PerceptualLoss(nn.Module):
    """
    Perceptual loss using pretrained network
    (Optional, can improve quality)
    """
    
    def __init__(self):
        super().__init__()
        # Could use a pretrained audio classifier here
        # For simplicity, we'll use feature matching loss instead
    
    def forward(self, generated, target):
        # Placeholder
        return 0

# Test the losses
if __name__ == "__main__":
    # Create loss module
    loss_fn = VoiceConversionLoss()
    
    # Test inputs
    batch_size = 4
    n_mels = 80
    time_steps = 100
    
    generated = torch.randn(batch_size, n_mels, time_steps)
    target = torch.randn(batch_size, n_mels, time_steps)
    
    # Test reconstruction loss
    recon_loss = loss_fn.reconstruction_loss(generated, target)
    print(f"Reconstruction loss: {recon_loss.item():.4f}")
    
    # Test adversarial loss
    disc_outputs = [torch.randn(batch_size, 1, time_steps // (2**i)) for i in range(3)]
    adv_loss = loss_fn.adversarial_loss_generator(disc_outputs)
    print(f"Adversarial loss: {adv_loss.item():.4f}")
    
    print("\nLoss module created successfully!")