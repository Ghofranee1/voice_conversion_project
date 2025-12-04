# training/train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import yaml
from tqdm import tqdm
import numpy as np

# Import models
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.content_encoder import ContentEncoder
from models.style_encoder import StyleEncoder
from models.generator import Generator
from models.discriminator import Discriminator
from utils.losses import VoiceConversionLoss
from utils.dataset import create_dataloaders
from utils.audio_processing import AudioProcessor

class Trainer:
    """
    Main trainer class for voice conversion
    """
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create models
        self.build_models()
        
        # Create optimizers
        self.build_optimizers()
        
        # Create loss functions
        self.criterion = VoiceConversionLoss(
            lambda_recon=config['loss']['lambda_recon'],
            lambda_adv=config['loss']['lambda_adv'],
            lambda_fm=config['loss']['lambda_fm'],
            lambda_identity=config['loss']['lambda_identity'],
            lambda_content=config['loss']['lambda_content']
        )
        
        # Create dataloaders
        self.train_loader, self.val_loader = create_dataloaders(
            processed_dir=config['data']['processed_dir'],
            speaker_files_path=config['data']['speaker_files_path'],
            speaker_embeddings_path=config['data']['speaker_embeddings_path'],
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers']
        )
        
        # Tensorboard writer
        self.writer = SummaryWriter(config['logging']['log_dir'])
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        
        # Audio processor for saving samples
        self.audio_processor = AudioProcessor()
    
    def build_models(self):
        """Build all models"""
        config = self.config['model']
        
        # Content Encoder
        self.content_encoder = ContentEncoder(
            input_dim=config['n_mels'],
            content_dim=config['content_dim'],
            hidden_dim=config['hidden_dim'],
            num_conv_layers=config['num_conv_layers'],
            num_transformer_layers=config['num_transformer_layers']
        ).to(self.device)
        
        # Style Encoder
        self.style_encoder = StyleEncoder(
            input_dim=config['n_mels'],
            style_dim=config['style_dim'],
            hidden_dims=config['style_hidden_dims']
        ).to(self.device)
        
        # Generator
        self.generator = Generator(
            content_dim=config['content_dim'],
            style_dim=config['style_dim'],
            output_dim=config['n_mels'],
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_generator_layers']
        ).to(self.device)
        
        # Discriminator
        self.discriminator = Discriminator(
            input_dim=config['n_mels'],
            num_scales=config['num_discriminator_scales']
        ).to(self.device)
        
        print("Models built successfully!")
        print(f"Content Encoder params: {self.count_parameters(self.content_encoder):,}")
        print(f"Style Encoder params: {self.count_parameters(self.style_encoder):,}")
        print(f"Generator params: {self.count_parameters(self.generator):,}")
        print(f"Discriminator params: {self.count_parameters(self.discriminator):,}")
    
    def build_optimizers(self):
        """Build optimizers"""
        config = self.config['training']
        
        # Generator parameters (content encoder + style encoder + generator)
        generator_params = list(self.content_encoder.parameters()) + \
                          list(self.style_encoder.parameters()) + \
                          list(self.generator.parameters())
        
        self.optimizer_G = optim.Adam(
            generator_params,
            lr=config['lr_G'],
            betas=(config['beta1'], config['beta2'])
        )
        
        self.optimizer_D = optim.Adam(
            self.discriminator.parameters(),
            lr=config['lr_D'],
            betas=(config['beta1'], config['beta2'])
        )
        
        # Learning rate schedulers
        self.scheduler_G = optim.lr_scheduler.StepLR(
            self.optimizer_G,
            step_size=config['lr_decay_step'],
            gamma=config['lr_decay_gamma']
        )
        
        self.scheduler_D = optim.lr_scheduler.StepLR(
            self.optimizer_D,
            step_size=config['lr_decay_step'],
            gamma=config['lr_decay_gamma']
        )
    
    def train_epoch(self):
        """Train for one epoch"""
        self.content_encoder.train()
        self.style_encoder.train()
        self.generator.train()
        self.discriminator.train()
        
        epoch_losses_G = []
        epoch_losses_D = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            source_mel = batch['source_mel'].to(self.device)
            target_mel = batch['target_mel'].to(self.device)
            target_embedding = batch['target_embedding'].to(self.device)
            
            # ===== Train Discriminator =====
            self.optimizer_D.zero_grad()
            
            # Extract content and style
            with torch.no_grad():
                source_content = self.content_encoder(source_mel)
                target_style = self.style_encoder(target_mel)
                
                # Generate fake mel
                generated_mel = self.generator(source_content, target_style)
            
            # Discriminator on real and fake
            disc_real_outputs, real_features = self.discriminator(target_mel)
            disc_fake_outputs, fake_features = self.discriminator(generated_mel.detach())
            
            # Compute discriminator loss
            loss_D = self.criterion.compute_discriminator_loss(
                disc_real_outputs, disc_fake_outputs
            )
            
            # Backward and optimize
            loss_D.backward()
            self.optimizer_D.step()
            
            # ===== Train Generator =====
            self.optimizer_G.zero_grad()
            
            # Extract features
            source_content = self.content_encoder(source_mel)
            target_style = self.style_encoder(target_mel)
            
            # Generate mel
            generated_mel = self.generator(source_content, target_style)
            
            # Discriminator on generated
            disc_fake_outputs, fake_features = self.discriminator(generated_mel)
            disc_real_outputs, real_features = self.discriminator(target_mel)
            
            # Compute generator loss
            loss_G, loss_dict = self.criterion.compute_generator_loss(
                generated=generated_mel,
                target=target_mel,
                disc_fake_outputs=disc_fake_outputs,
                real_features=real_features,
                fake_features=fake_features,
                source_content_features=source_content,
                target_style_embedding=target_style,
                content_encoder=self.content_encoder,
                style_encoder=self.style_encoder
            )
            
            # Backward and optimize
            loss_G.backward()
            self.optimizer_G.step()
            
            # Record losses
            epoch_losses_G.append(loss_G.item())
            epoch_losses_D.append(loss_D.item())
            
            # Update progress bar
            pbar.set_postfix({
                'G': f"{loss_G.item():.4f}",
                'D': f"{loss_D.item():.4f}"
            })
            
            # Log to tensorboard
            if self.global_step % self.config['logging']['log_interval'] == 0:
                self.writer.add_scalar('Loss/Generator', loss_G.item(), self.global_step)
                self.writer.add_scalar('Loss/Discriminator', loss_D.item(), self.global_step)
                
                for key, value in loss_dict.items():
                    if key != 'total':
                        self.writer.add_scalar(f'Loss/{key}', value.item(), self.global_step)
            
            self.global_step += 1
        
        # Return average losses
        return np.mean(epoch_losses_G), np.mean(epoch_losses_D)
    
    @torch.no_grad()
    def validate(self):
        """Validate the model"""
        self.content_encoder.eval()
        self.style_encoder.eval()
        self.generator.eval()
        self.discriminator.eval()
        
        val_losses = []
        
        for batch in tqdm(self.val_loader, desc="Validation"):
            source_mel = batch['source_mel'].to(self.device)
            target_mel = batch['target_mel'].to(self.device)
            
            # Generate
            source_content = self.content_encoder(source_mel)
            target_style = self.style_encoder(target_mel)
            generated_mel = self.generator(source_content, target_style)
            
            # Compute reconstruction loss
            loss = self.criterion.reconstruction_loss(generated_mel, target_mel)
            val_losses.append(loss.item())
        
        return np.mean(val_losses)
    
    def save_checkpoint(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'content_encoder': self.content_encoder.state_dict(),
            'style_encoder': self.style_encoder.state_dict(),
            'generator': self.generator.state_dict(),
            'discriminator': self.discriminator.state_dict(),
            'optimizer_G': self.optimizer_G.state_dict(),
            'optimizer_D': self.optimizer_D.state_dict(),
            'config': self.config
        }
        
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        torch.save(checkpoint, filename)
        print(f"Checkpoint saved: {filename}")
    
    def load_checkpoint(self, filename):
        """Load model checkpoint"""
        checkpoint = torch.load(filename, map_location=self.device)
        
        self.content_encoder.load_state_dict(checkpoint['content_encoder'])
        self.style_encoder.load_state_dict(checkpoint['style_encoder'])
        self.generator.load_state_dict(checkpoint['generator'])
        self.discriminator.load_state_dict(checkpoint['discriminator'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        print(f"Checkpoint loaded: {filename}")
    
    def train(self):
        """Main training loop"""
        num_epochs = self.config['training']['num_epochs']
        
        print(f"\n{'='*50}")
        print(f"Starting training for {num_epochs} epochs")
        print(f"{'='*50}\n")
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            loss_G, loss_D = self.train_epoch()
            
            # Validate
            val_loss = self.validate()
            
            print(f"\nEpoch {epoch}: G={loss_G:.4f}, D={loss_D:.4f}, Val={val_loss:.4f}")
            
            # Save checkpoint
            if (epoch + 1) % self.config['logging']['save_interval'] == 0:
                self.save_checkpoint(
                    f"{self.config['logging']['checkpoint_dir']}/checkpoint_epoch_{epoch}.pt"
                )
            
            # Update learning rate
            self.scheduler_G.step()
            self.scheduler_D.step()
        
        print("\nTraining complete!")
        self.save_checkpoint(
            f"{self.config['logging']['checkpoint_dir']}/checkpoint_final.pt"
        )
    
    def count_parameters(self, model):
        """Count trainable parameters"""
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Load config - try multiple locations
    config_paths = [
        'training/config.yaml',
        'config.yaml',
        os.path.join(os.path.dirname(__file__), 'config.yaml')
    ]
    
    config = None
    for config_path in config_paths:
        if os.path.exists(config_path):
            print(f"Loading config from: {config_path}")
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            break
    
    if config is None:
        print("ERROR: config.yaml not found!")
        print("Please create config.yaml in one of these locations:")
        for path in config_paths:
            print(f"  - {path}")
        print("\nYou can run: python create_config.py")
        sys.exit(1)
    
    # Create trainer
    trainer = Trainer(config)
    
    # Train
    trainer.train()