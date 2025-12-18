"""
STEP 4: Training Pipeline
--------------------------
Fine-tune English→Hebrew translation model with:
- FP16 mixed precision (6GB GPU optimized)
- Gradient accumulation
- Dataset-constrained learning
- Checkpoint saving
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup
import pandas as pd
from tqdm import tqdm
import time
import os

from model import HebrewTranslationModel, TranslationDataset

print("="*60)
print("ENGLISH → HEBREW TRANSLATION TRAINING")
print("="*60)

# ============ CONFIGURATION ============
BATCH_SIZE = 4  # Small for 6GB GPU
ACCUMULATION_STEPS = 4  # Effective batch size = 16
EPOCHS = 3
LEARNING_RATE = 5e-5
MAX_LENGTH = 128
WARMUP_STEPS = 500

# Paths
MODEL_SAVE_DIR = "../models/hebrew_translator"
CHECKPOINT_DIR = "../models/checkpoints"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ============ LOAD DATA ============
print("\n[1/7] Loading datasets...")
train_df = pd.read_csv("../data/train.csv")
val_df = pd.read_csv("../data/val.csv")

print(f"Train: {len(train_df):,} pairs")
print(f"Validation: {len(val_df):,} pairs")

# ============ INITIALIZE MODEL ============
print("\n[2/7] Initializing model...")
model = HebrewTranslationModel(device=torch.device('cuda'))

# Create datasets
train_dataset = TranslationDataset(
    train_df['english'].tolist(),
    train_df['hebrew'].tolist(),
    model.tokenizer,
    max_length=MAX_LENGTH
)

val_dataset = TranslationDataset(
    val_df['english'].tolist(),
    val_df['hebrew'].tolist(),
    model.tokenizer,
    max_length=MAX_LENGTH
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

print(f"Training batches: {len(train_loader):,}")
print(f"Validation batches: {len(val_loader):,}")

# ============ OPTIMIZER & SCHEDULER ============
print("\n[3/7] Setting up optimizer...")
optimizer = AdamW(model.model.parameters(), lr=LEARNING_RATE)

total_steps = len(train_loader) * EPOCHS // ACCUMULATION_STEPS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=WARMUP_STEPS,
    num_training_steps=total_steps
)

# Enable FP16 (mixed precision)
scaler = torch.cuda.amp.GradScaler()
print("✓ FP16 mixed precision enabled")

# ============ TRAINING LOOP ============
print("\n[4/7] Starting training...")
print(f"Epochs: {EPOCHS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Gradient accumulation: {ACCUMULATION_STEPS}")
print(f"Effective batch size: {BATCH_SIZE * ACCUMULATION_STEPS}")
print(f"Learning rate: {LEARNING_RATE}")

best_val_loss = float('inf')

for epoch in range(EPOCHS):
    print("\n" + "="*60)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("="*60)
    
    # ===== TRAINING =====
    model.model.train()
    train_loss = 0
    optimizer.zero_grad()
    
    progress_bar = tqdm(train_loader, desc="Training")
    
    for step, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(model.device)
        attention_mask = batch['attention_mask'].to(model.device)
        labels = batch['labels'].to(model.device)
        
        # Forward pass with mixed precision
        with torch.cuda.amp.autocast():
            outputs = model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss / ACCUMULATION_STEPS
        
        # Backward pass
        scaler.scale(loss).backward()
        
        # Update weights every ACCUMULATION_STEPS
        if (step + 1) % ACCUMULATION_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
        
        train_loss += loss.item() * ACCUMULATION_STEPS
        progress_bar.set_postfix({'loss': f'{loss.item() * ACCUMULATION_STEPS:.4f}'})
    
    avg_train_loss = train_loss / len(train_loader)
    
    # ===== VALIDATION =====
    model.model.eval()
    val_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            input_ids = batch['input_ids'].to(model.device)
            attention_mask = batch['attention_mask'].to(model.device)
            labels = batch['labels'].to(model.device)
            
            outputs = model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            val_loss += outputs.loss.item()
    
    avg_val_loss = val_loss / len(val_loader)
    
    # ===== LOGGING =====
    print(f"\nEpoch {epoch + 1} Results:")
    print(f"  Train Loss: {avg_train_loss:.4f}")
    print(f"  Val Loss:   {avg_val_loss:.4f}")
    
    # ===== SAVE BEST MODEL =====
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        model.save_model(MODEL_SAVE_DIR)
        print(f"  ✓ Best model saved (Val Loss: {avg_val_loss:.4f})")
    
    # ===== SAVE CHECKPOINT =====
    checkpoint_path = f"{CHECKPOINT_DIR}/checkpoint_epoch_{epoch+1}.pt"
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': avg_train_loss,
        'val_loss': avg_val_loss,
    }, checkpoint_path)
    print(f"  ✓ Checkpoint saved: {checkpoint_path}")

# ============ FINAL TEST ============
print("\n" + "="*60)
print("[5/7] Testing on sample sentences...")
print("="*60)

test_sentences = [
    "Hello, how are you?",
    "The weather is nice today.",
    "I love learning new languages.",
    "This is a test sentence.",
    "Thank you very much."
]

translations = model.translate(test_sentences, num_beams=5)

for eng, heb in zip(test_sentences, translations):
    print(f"\nEN: {eng}")
    print(f"HE: {heb}")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"\n✓ Best model saved to: {MODEL_SAVE_DIR}")
print(f"✓ Best validation loss: {best_val_loss:.4f}")
print(f"✓ Total epochs: {EPOCHS}")
