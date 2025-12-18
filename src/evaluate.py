"""
STEP 6: Evaluation Script
--------------------------
Evaluate translation quality using BLEU and other metrics
"""

import pandas as pd
from sacrebleu.metrics import BLEU
from model import HebrewTranslationModel
from tqdm import tqdm

print("="*60)
print("TRANSLATION EVALUATION")
print("="*60)

# Load test data
print("\n[1/4] Loading test dataset...")
test_df = pd.read_csv("../data/test.csv")
print(f"Test pairs: {len(test_df):,}")

# Load model
print("\n[2/4] Loading model...")
model = HebrewTranslationModel()
model.load_model("../models/hebrew_translator")

# Generate translations
print("\n[3/4] Generating translations...")
english_texts = test_df['english'].tolist()
reference_hebrew = test_df['hebrew'].tolist()

batch_size = 16
generated_hebrew = []

for i in tqdm(range(0, len(english_texts), batch_size)):
    batch = english_texts[i:i+batch_size]
    translations = model.translate(batch, num_beams=5)
    generated_hebrew.extend(translations)

# Calculate BLEU score
print("\n[4/4] Calculating metrics...")
bleu = BLEU()

# BLEU expects references as list of lists
references = [[ref] for ref in reference_hebrew]
score = bleu.corpus_score(generated_hebrew, [reference_hebrew])

print("\n" + "="*60)
print("EVALUATION RESULTS")
print("="*60)
print(f"\nBLEU Score: {score.score:.2f}")
print(f"Test samples: {len(test_df):,}")

# Additional statistics
print("\n" + "="*60)
print("LENGTH STATISTICS")
print("="*60)

avg_ref_len = sum(len(s.split()) for s in reference_hebrew) / len(reference_hebrew)
avg_gen_len = sum(len(s.split()) for s in generated_hebrew) / len(generated_hebrew)

print(f"Average reference length: {avg_ref_len:.1f} words")
print(f"Average generated length: {avg_gen_len:.1f} words")
print(f"Length ratio: {avg_gen_len/avg_ref_len:.2f}")

# Show sample translations
print("\n" + "="*60)
print("SAMPLE TRANSLATIONS")
print("="*60)

for i in range(5):
    print(f"\n--- Sample {i+1} ---")
    print(f"English:   {english_texts[i]}")
    print(f"Reference: {reference_hebrew[i]}")
    print(f"Generated: {generated_hebrew[i]}")

# Save results
output_df = pd.DataFrame({
    'english': english_texts,
    'reference_hebrew': reference_hebrew,
    'generated_hebrew': generated_hebrew
})

output_df.to_csv("../outputs/evaluation_results.csv", index=False)
print(f"\n✓ Detailed results saved to: ../outputs/evaluation_results.csv")

# Save summary
with open("../outputs/evaluation_summary.txt", 'w', encoding='utf-8') as f:
    f.write("="*60 + "\n")
    f.write("ENGLISH → HEBREW TRANSLATION EVALUATION\n")
    f.write("="*60 + "\n\n")
    f.write(f"BLEU Score: {score.score:.2f}\n")
    f.write(f"Test samples: {len(test_df):,}\n")
    f.write(f"Average reference length: {avg_ref_len:.1f} words\n")
    f.write(f"Average generated length: {avg_gen_len:.1f} words\n")
    f.write(f"Length ratio: {avg_gen_len/avg_ref_len:.2f}\n\n")
    f.write("NOTE: BLEU score has limitations for colloquial translation.\n")
    f.write("Human evaluation is recommended for meaning preservation.\n")

print(f"✓ Summary saved to: ../outputs/evaluation_summary.txt")

print("\n" + "="*60)
print("EVALUATION COMPLETE")
print("="*60)
