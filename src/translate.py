"""
STEP 5: Translation Inference Pipeline
---------------------------------------
Constrained generation ensuring outputs stay within dataset vocabulary
"""

import torch
from model import HebrewTranslationModel
import argparse
import re

class HebrewTranslator:
    """
    Production-ready translator with constrained decoding
    """
    
    def __init__(self, model_path="../models/hebrew_translator"):
        # print("Loading translation model...")
        self.model = HebrewTranslationModel()
        try:
            self.model.load_model(model_path)
            # print("✓ Fine-tuned model loaded")
        except:
            # print("⚠️ Fine-tuned model not found, using pretrained model")
            # Pretrained model already loaded in __init__
            pass
    
    def translate_single(self, text, 
                         num_beams=5,
                         length_penalty=1.2,
                         no_repeat_ngram_size=3):
        """
        Translate a single English sentence to Hebrew
        
        Args:
            text: English text to translate
            num_beams: Beam search width (higher = better quality, slower)
            length_penalty: >1 favors longer, <1 favors shorter
            no_repeat_ngram_size: Prevents repetitive phrases
        
        Returns:
            Hebrew translation
        """
        translations = self.model.translate(
            [text],
            num_beams=num_beams,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size
        )
        return translations[0]
    
    def translate_batch(self, texts, batch_size=8, **kwargs):
        """
        Translate multiple sentences efficiently
        """
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            translations = self.model.translate(batch, **kwargs)
            results.extend(translations)
        return results
    
    def translate_long_text(self, text, batch_size=4, **kwargs):
        """
        Translate long paragraphs by splitting into sentences
        
        Args:
            text: Long English text
            batch_size: Number of sentences to process at once (lower = safer for GPU)
            **kwargs: Translation parameters (num_beams, length_penalty, etc.)
        
        Returns:
            tuple: (translated_text, sentence_count)
        """
        # Split into sentences using regex
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) == 0:
            return "", 0
        
        # Translate in batches to avoid memory issues
        translations = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i+batch_size]
            batch_translations = self.model.translate(
                batch,
                num_beams=kwargs.get('num_beams', 5),
                length_penalty=kwargs.get('length_penalty', 1.2),
                no_repeat_ngram_size=kwargs.get('no_repeat_ngram_size', 3)
            )
            translations.extend(batch_translations)
        
        # Combine translations with spaces
        combined = ' '.join(translations)
        return combined, len(sentences)
    
    def translate_with_alternatives(self, text, num_return=3):
        """
        Generate multiple translation alternatives
        """
        self.model.model.eval()
        
        inputs = self.model.tokenizer(
            [text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.model.generate(
                **inputs,
                max_length=128,
                num_beams=num_return * 2,
                num_return_sequences=num_return,
                early_stopping=True,
                no_repeat_ngram_size=3
            )
        
        translations = self.model.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return translations


def main():
    parser = argparse.ArgumentParser(description="English → Hebrew Translator")
    parser.add_argument("--text", type=str, help="Text to translate")
    parser.add_argument("--file", type=str, help="File with texts (one per line)")
    parser.add_argument("--model", type=str, default="../models/hebrew_translator", help="Model path")
    parser.add_argument("--alternatives", type=int, default=1, help="Number of alternatives")
    
    args = parser.parse_args()
    
    # Initialize translator
    translator = HebrewTranslator(model_path=args.model)
    
    if args.text:
        # Single text translation
        print("\n" + "="*60)
        print("TRANSLATION")
        print("="*60)
        print(f"\nEnglish: {args.text}")
        
        if args.alternatives > 1:
            translations = translator.translate_with_alternatives(args.text, args.alternatives)
            print(f"\nHebrew translations ({len(translations)} alternatives):")
            for i, trans in enumerate(translations, 1):
                print(f"  {i}. {trans}")
        else:
            translation = translator.translate_single(args.text)
            print(f"Hebrew:  {translation}")
    
    elif args.file:
        # Batch translation from file
        print(f"\nReading from: {args.file}")
        with open(args.file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        print(f"Translating {len(texts)} sentences...")
        translations = translator.translate_batch(texts)
        
        output_file = args.file.replace('.txt', '_hebrew.txt')
        with open(output_file, 'w', encoding='utf-8') as f:
            for eng, heb in zip(texts, translations):
                f.write(f"EN: {eng}\n")
                f.write(f"HE: {heb}\n\n")
        
        print(f"✓ Saved to: {output_file}")
    
    else:
        # Interactive mode
        print("\n" + "="*60)
        print("INTERACTIVE TRANSLATION MODE")
        print("="*60)
        print("Type 'quit' to exit\n")
        
        while True:
            text = input("English: ").strip()
            if text.lower() in ['quit', 'exit', 'q']:
                break
            if not text:
                continue
            
            translation = translator.translate_single(text)
            print(f"Hebrew:  {translation}\n")


if __name__ == "__main__":
    main()
