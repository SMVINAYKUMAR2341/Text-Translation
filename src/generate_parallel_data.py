"""
STEP 1: Generate English-Hebrew Parallel Data
----------------------------------------------
Since we only have monolingual Hebrew text, we create synthetic 
English-Hebrew pairs using pretrained back-translation.

This ensures:
- Dataset vocabulary is preserved
- We have parallel data for fine-tuning
- Translation pairs reflect dataset style
"""

import pandas as pd
import torch
from transformers import MarianMTModel, MarianTokenizer
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("CREATING ENGLISH-HEBREW PARALLEL DATA")
print("="*60)

# Load cleaned Hebrew dataset
print("\n[1/5] Loading Hebrew dataset...")
df = pd.read_csv("../../train_data.csv")
hebrew_texts = df['text'].tolist()
print(f"Loaded {len(hebrew_texts):,} Hebrew sentences")

# Initialize Hebrew → English back-translation model
print("\n[2/5] Loading Hebrew → English translation model...")
model_name = "Helsinki-NLP/opus-mt-tc-big-he-en"
tokenizer_he_en = MarianTokenizer.from_pretrained(model_name)
model_he_en = MarianMTModel.from_pretrained(model_name)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_he_en = model_he_en.to(device)
model_he_en.eval()
print(f"Model loaded on {device}")

# Back-translate Hebrew → English
print("\n[3/5] Back-translating Hebrew → English...")
print("This creates synthetic English sentences from Hebrew data")

english_texts = []
batch_size = 16

for i in tqdm(range(0, len(hebrew_texts), batch_size)):
    batch = hebrew_texts[i:i+batch_size]
    
    try:
        # Tokenize
        inputs = tokenizer_he_en(batch, return_tensors="pt", padding=True, 
                                truncation=True, max_length=128).to(device)
        
        # Generate English
        with torch.no_grad():
            outputs = model_he_en.generate(
                **inputs,
                max_length=128,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3
            )
        
        # Decode
        translations = tokenizer_he_en.batch_decode(outputs, skip_special_tokens=True)
        english_texts.extend(translations)
        
    except Exception as e:
        print(f"\nError at batch {i}: {e}")
        # Fallback: add placeholder
        english_texts.extend(["[ERROR]"] * len(batch))

print(f"\nGenerated {len(english_texts):,} English translations")

# Create parallel dataset
print("\n[4/5] Creating parallel dataset...")
parallel_df = pd.DataFrame({
    'english': english_texts,
    'hebrew': hebrew_texts
})

# Remove any error rows
parallel_df = parallel_df[parallel_df['english'] != '[ERROR]']
print(f"Final parallel dataset: {len(parallel_df):,} pairs")

# Save
output_path = "../data/parallel_data.csv"
parallel_df.to_csv(output_path, index=False)
print(f"\n[5/5] Saved to {output_path}")

# Show samples
print("\n" + "="*60)
print("SAMPLE PARALLEL DATA")
print("="*60)
for i in range(5):
    print(f"\nEnglish: {parallel_df.iloc[i]['english']}")
    print(f"Hebrew:  {parallel_df.iloc[i]['hebrew']}")

print("\n" + "="*60)
print("✓ PARALLEL DATA GENERATION COMPLETE")
print("="*60)
print(f"\nDataset saved: {output_path}")
print(f"Total pairs: {len(parallel_df):,}")
