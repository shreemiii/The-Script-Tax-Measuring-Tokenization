import sys
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
import jiwer

# Force UTF-8 for output file
with open("test_translit_out.txt", "w", encoding="utf-8") as f:
    gur_text = "ਪੰਜਾਬੀ ਇੱਕ ਬਹੁਤ ਹੀ ਸੁੰਦਰ ਭਾਸ਼ਾ ਹੈ।"
    # Gurmukhi -> Urdu (Shahmukhi proxy)
    try:
        sha_text = transliterate(gur_text, 'gurmukhi', 'urdu')
        f.write(f"Original: {gur_text}\n")
        f.write(f"Shahmukhi: {sha_text}\n")

        # Urdu -> Gurmukhi (Back transliteration)
        back_text = transliterate(sha_text, 'urdu', 'gurmukhi')
        f.write(f"Back: {back_text}\n")
        
        # Calculate CER
        cer = jiwer.cer(gur_text, back_text)
        f.write(f"CER: {cer}\n")
        
        print("Success! Check test_translit_out.txt")

    except Exception as e:
        f.write(f"Error: {e}\n")
        print(f"Error: {e}")
