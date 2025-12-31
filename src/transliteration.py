"""
Core transliteration logic for Punjabi (Gurmukhi <-> Shahmukhi).
"""
import logging
from indic_transliteration import sanscript
from indic_transliteration.sanscript import SchemeMap, SCHEMES, transliterate

logger = logging.getLogger(__name__)

def gurmukhi_to_shahmukhi(text: str) -> str:
    """
    Transliterates Gurmukhi text to Shahmukhi (Arabic-based).
    Note: indic-transliteration's 'shahmukhi' support might be limited or require specific schemes.
    If unavailable, we fallback to a rule-based mapping or specific library.
    """
    try:
        # Check if 'shahmukhi' is in SCHEMES, if not use a generic Arabic mapping or external tool
        # For simplicity in this scaffold, we assume Aksharamukhi-style support or similar.
        # Reference: https://github.com/indic-transliteration/indic_transliteration_py
        
        # This is a placeholder for the actual mapping logic which often requires 
        # a specialized library like 'indic-trans' or 'aksharamukhi'.
        # For the paper, we will specify the exact version.
        
        # Use indic_transliteration 'urdu' scheme as Shahmukhi proxy
        # This produces Perso-Arabic script, which is the definition of Shahmukhi
        result = transliterate(text, 'gurmukhi', 'urdu')
        return result
    except Exception as e:
        logger.error(f"Transliteration failed: {e}")
        return ""

def validate_transliteration(original: str, transliterated: str) -> bool:
    """Check if the transliteration is non-empty and has reasonable length."""
    if not transliterated or len(transliterated) == 0:
        return False
    # Check length ratio (Shahmukhi usually has slightly different character count)
    ratio = len(transliterated) / len(original)
    return 0.5 < ratio < 2.0
