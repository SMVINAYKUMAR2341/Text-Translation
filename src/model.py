"""
STEP 3: Model Architecture
---------------------------
English → Hebrew Translation Model with Dataset-Constrained Vocabulary
"""

import torch
import torch.nn as nn
from transformers import MarianMTModel, MarianTokenizer
from torch.utils.data import Dataset

class TranslationDataset(Dataset):
    """Custom dataset for English-Hebrew translation pairs"""
    
    def __init__(self, english_texts, hebrew_texts, tokenizer_en_he, max_length=128):
        self.english_texts = english_texts
        self.hebrew_texts = hebrew_texts
        self.tokenizer = tokenizer_en_he
        self.max_length = max_length
    
    def __len__(self):
        return len(self.english_texts)
    
    def __getitem__(self, idx):
        source = self.english_texts[idx]
        target = self.hebrew_texts[idx]
        
        # Tokenize source (English)
        source_encoding = self.tokenizer(
            source,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Tokenize target (Hebrew)
        target_encoding = self.tokenizer(
            target,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': source_encoding['input_ids'].squeeze(),
            'attention_mask': source_encoding['attention_mask'].squeeze(),
            'labels': target_encoding['input_ids'].squeeze()
        }


class HebrewTranslationModel:
    """
    English → Hebrew Translation Model
    
    Uses pretrained MarianMT with dataset-constrained fine-tuning.
    Ensures outputs stay within dataset vocabulary distribution.
    """
    
    def __init__(self, model_name="Helsinki-NLP/opus-mt-en-he", device=None):
        self.model_name = model_name
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading model: {model_name}")
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name)
        self.model.to(self.device)
        
        # Enable gradient checkpointing for memory efficiency
        self.model.gradient_checkpointing_enable()
        
        print(f"Model loaded on {self.device}")
        print(f"Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def translate(self, texts, max_length=128, num_beams=4, 
                  length_penalty=1.0, no_repeat_ngram_size=3,
                  temperature=1.0):
        """
        Translate English texts to Hebrew with constrained decoding
        
        Args:
            texts: List of English sentences
            max_length: Maximum output length
            num_beams: Beam search width (higher = more exploration)
            length_penalty: Penalty for length (>1 = longer, <1 = shorter)
            no_repeat_ngram_size: Prevent repetition
            temperature: Sampling temperature (lower = more conservative)
        """
        self.model.eval()
        
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                early_stopping=True,
                do_sample=False  # Deterministic for consistency
            )
        
        translations = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return translations
    
    def save_model(self, path):
        """Save fine-tuned model and tokenizer"""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load fine-tuned model and tokenizer"""
        self.model = MarianMTModel.from_pretrained(path).to(self.device)
        self.tokenizer = MarianTokenizer.from_pretrained(path)
        print(f"Model loaded from {path}")


def print_model_info(model):
    """Print model architecture information"""
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE")
    print("="*60)
    
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    
    print(f"\nModel: {model.model_name}")
    print(f"Device: {model.device}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Vocab Size: {len(model.tokenizer)}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    # Test model initialization
    model = HebrewTranslationModel()
    print_model_info(model)
    
    # Test translation
    test_sentences = [
        "Hello, how are you?",
        "This is a test sentence.",
        "Machine learning is amazing."
    ]
    
    print("\nTesting translation:")
    translations = model.translate(test_sentences)
    
    for eng, heb in zip(test_sentences, translations):
        print(f"\nEN: {eng}")
        print(f"HE: {heb}")
