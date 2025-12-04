# preprocessing/compute_embeddings.py

import os
import json
import numpy as np
import torch
from resemblyzer import VoiceEncoder, preprocess_wav
from pathlib import Path
from tqdm import tqdm
import pickle

class SpeakerEmbeddingExtractor:
    """
    Extract speaker embeddings using Resemblyzer
    This captures the vocal style/identity of each speaker
    """
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        print(f"Initializing VoiceEncoder on {device}...")
        self.encoder = VoiceEncoder(device=device)
        self.device = device
        
    def extract_embedding(self, wav_path):
        """
        Extract embedding from a single audio file
        Returns: numpy array of shape (256,)
        """
        try:
            # Preprocess audio (Resemblyzer expects 16kHz)
            wav = preprocess_wav(wav_path)
            
            # Extract embedding
            embedding = self.encoder.embed_utterance(wav)
            
            return embedding
        except Exception as e:
            print(f"Error processing {wav_path}: {e}")
            return None
    
    def extract_speaker_embeddings(self, speaker_files, max_files_per_speaker=50):
        """
        Extract embeddings for all speakers
        Average multiple files per speaker for robustness
        
        Args:
            speaker_files: dict {speaker_id: [list of wav files]}
            max_files_per_speaker: how many files to use per speaker
            
        Returns:
            dict {speaker_id: average_embedding}
        """
        print("\nSTEP 3: Computing Speaker Embeddings")
        print("=" * 50)
        
        speaker_embeddings = {}
        
        for speaker_id, files in tqdm(speaker_files.items(), desc="Processing speakers"):
            # Limit number of files for efficiency
            selected_files = files[:max_files_per_speaker]
            
            embeddings = []
            for wav_file in selected_files:
                emb = self.extract_embedding(wav_file)
                if emb is not None:
                    embeddings.append(emb)
            
            if len(embeddings) > 0:
                # Average embeddings for this speaker
                avg_embedding = np.mean(embeddings, axis=0)
                speaker_embeddings[speaker_id] = avg_embedding
                
                print(f"  {speaker_id}: {len(embeddings)} files, embedding shape {avg_embedding.shape}")
            else:
                print(f"  {speaker_id}: No valid embeddings!")
        
        print(f"\nTotal speakers with embeddings: {len(speaker_embeddings)}")
        return speaker_embeddings
    
    def save_embeddings(self, speaker_embeddings, output_dir='data/speaker_embeddings'):
        """
        Save embeddings to disk
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save as pickle
        pickle_path = os.path.join(output_dir, 'speaker_embeddings.pkl')
        with open(pickle_path, 'wb') as f:
            pickle.dump(speaker_embeddings, f)
        print(f"Saved embeddings to {pickle_path}")
        
        # Also save as numpy for easy loading
        npz_path = os.path.join(output_dir, 'speaker_embeddings.npz')
        np.savez(npz_path, **speaker_embeddings)
        print(f"Saved embeddings to {npz_path}")
        
        # Save metadata
        metadata = {
            'num_speakers': len(speaker_embeddings),
            'embedding_dim': list(speaker_embeddings.values())[0].shape[0],
            'speaker_ids': list(speaker_embeddings.keys())
        }
        
        metadata_path = os.path.join(output_dir, 'embedding_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved metadata to {metadata_path}")
        
        return pickle_path, npz_path
    
    def load_embeddings(self, embedding_path):
        """
        Load precomputed embeddings
        """
        if embedding_path.endswith('.pkl'):
            with open(embedding_path, 'rb') as f:
                return pickle.load(f)
        elif embedding_path.endswith('.npz'):
            data = np.load(embedding_path)
            return {key: data[key] for key in data.files}
        else:
            raise ValueError(f"Unknown file format: {embedding_path}")

def visualize_embeddings(speaker_embeddings, output_path='data/speaker_embeddings/embedding_viz.png'):
    """
    Visualize speaker embeddings using t-SNE or UMAP
    """
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    
    print("\nVisualizing speaker embeddings...")
    
    # Prepare data
    speaker_ids = list(speaker_embeddings.keys())
    embeddings = np.array([speaker_embeddings[spk] for spk in speaker_ids])
    
    # Reduce to 2D using t-SNE
    print("Running t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # Plot
    plt.figure(figsize=(12, 10))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.6)
    
    # Annotate some points
    for i, spk in enumerate(speaker_ids[:20]):  # Label first 20
        plt.annotate(spk, (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                    fontsize=8, alpha=0.7)
    
    plt.title('Speaker Embedding Space (t-SNE)', fontsize=14)
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved visualization to {output_path}")
    plt.close()

if __name__ == "__main__":
    # Load speaker files
    with open('data/speaker_files.json', 'r') as f:
        speaker_files = json.load(f)
    
    # Initialize extractor
    extractor = SpeakerEmbeddingExtractor()
    
    # Extract embeddings
    speaker_embeddings = extractor.extract_speaker_embeddings(
        speaker_files,
        max_files_per_speaker=30  # Average over 30 files per speaker
    )
    
    # Save embeddings
    extractor.save_embeddings(speaker_embeddings)
    
    # Visualize
    visualize_embeddings(speaker_embeddings)
    
    print("\n" + "=" * 50)
    print("Speaker embedding extraction complete!")
    print("=" * 50)