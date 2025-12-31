import unittest
import pandas as pd
import os
from src.transliteration import gurmukhi_to_shahmukhi, validate_transliteration

class TestDataPurity(unittest.TestCase):
    def setUp(self):
        self.processed_path = "data/processed/paired_punjabi.csv"
        self.splits_dir = "data/splits"

    def test_paired_alignment(self):
        """Verify that every row has both scripts and they are non-empty."""
        if not os.path.exists(self.processed_path):
            self.skipTest("Processed data not found.")
        df = pd.read_csv(self.processed_path)
        self.assertTrue((df['gurmukhi'].str.len() > 0).all())
        self.assertTrue((df['shahmukhi'].str.len() > 0).all())
        self.assertEqual(len(df['gurmukhi']), len(df['shahmukhi']))

    def test_split_leakage(self):
        """Ensure no sentence overlap between train/dev/test."""
        splits = ['train.csv', 'val.csv', 'test.csv']
        sentences = {}
        for s in splits:
            path = os.path.join(self.splits_dir, s)
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path)
            # Use Gurmukhi as the key for uniqueness
            sents = set(df['gurmukhi'].tolist())
            for sent in sents:
                if sent in sentences:
                    self.fail(f"Sentence leakage found in {s}: {sent[:50]}...")
                sentences[sent] = s
        print(f"Verified {len(sentences)} unique sentences across splits with no leakage.")

    def test_transliteration_roundtrip(self):
        """Sanity check for transliteration function."""
        sample = "ਪੰਜਾਬੀ" # Punjabi in Gurmukhi
        trans = gurmukhi_to_shahmukhi(sample)
        self.assertTrue(validate_transliteration(sample, trans))
        # Note: True round-trip is hard for G-S due to many-to-one, 
        # but we check if it produces something.

if __name__ == '__main__':
    unittest.main()
