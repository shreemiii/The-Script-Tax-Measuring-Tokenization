import os
import argparse
import logging
import requests
import bz2
import xml.etree.ElementTree as ET
import re
import json
import shutil
from pathlib import Path

import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Constants
GURMUKHI_RANGE = r'[\u0a00-\u0a7f]'
WIKI_DUMP_URL_TEMPLATE = "https://dumps.wikimedia.org/{wiki}/{date}/{wiki}-{date}-pages-articles.xml.bz2"

def clean_wikitext(text):
    """
    Aggressively clean wikitext to plain text using regex.
    This is a heuristic approach since we don't have mwparserfromhell.
    """
    if not text:
        return ""
    
    # Remove redirects
    if text.lower().startswith('#redirect'):
        return ""
    
    # Remove comments
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    
    # Remove references <ref>...</ref>
    text = re.sub(r'<ref.*?>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref.*?>', '', text)
    
    # Remove style tags
    text = re.sub(r'<(style|script).*?>.*?</\1>', '', text, flags=re.DOTALL)
    
    # Remove any other HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove {{templates}} (nested ones are hard with regex, we do best effort/iterative)
    # Simple recursive removal of {{...}}
    for _ in range(3): # depth 3
        text = re.sub(r'\{\{[^\{\}]*?\}\}', '', text, flags=re.DOTALL)
        
    # Remove [[File:...]] or [[Image:...]]
    text = re.sub(r'\[\[(File|Image|Category):.*?\]\]', '', text, flags=re.IGNORECASE)
    
    # Handle Links [[Target|Text]] -> Text, [[Target]] -> Target
    # We do this iteratively to handle some nesting
    def replace_link(match):
        content = match.group(1)
        if '|' in content:
            return content.split('|')[-1]
        return content
    
    for _ in range(3):
        text = re.sub(r'\[\[([^\[\]]+?)\]\]', replace_link, text)
        
    # Remove table markup {| ... |}
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
    
    # Remove formatting '''bold''' ''italic''
    text = re.sub(r"''+", '', text)
    
    # Remove excess whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def split_sentences(text):
    """
    Split text into sentences using Gurmukhi dandi (|) and standard punctuation.
    """
    # Replace Gurmukhi Dandi with a placeholder for splitting
    text = text.replace('।', '|<STOP>')
    text = text.replace('?', '?<STOP>')
    text = text.replace('!', '!<STOP>')
    text = text.replace('.', '.<STOP>')
    text = text.replace('\n', '<STOP>') # Newlines are valid splitters too
    
    sentences = text.split('<STOP>')
    return [s.strip() for s in sentences if s.strip()]

def is_valid_gurmukhi_sentence(text):
    """
    Check if sentence is valid for our corpus.
    """
    # Length check
    if len(text) < 20 or len(text) > 300:
        return False
    
    # Must contain some Gurmukhi characters
    if not re.search(GURMUKHI_RANGE, text):
        return False
        
    # English/Latin character ratio check (avoid mixed code noise)
    latin_chars = len(re.findall(r'[a-zA-Z]', text))
    if latin_chars > len(text) * 0.2: # allow max 20% latin
        return False
        
    return True

def download_file(url, local_path):
    logger.info(f"Downloading {url} to {local_path}...")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(local_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    logger.info("Download complete.")

def stream_process_dump(dump_path, out_file, min_sentences):
    logger.info(f"Processing dump {dump_path}...")
    
    page_count = 0
    unique_sentences = set()
    
    # Open compressed file
    with bz2.open(dump_path, 'rt', encoding='utf-8') as bz_file:
        context = ET.iterparse(bz_file, events=('end',))
        
        current_text = None
        
        for event, elem in context:
            # Flexible tag matching (ignore namespace)
            tag = elem.tag.split('}')[-1]
            
            if tag == 'text':
                current_text = elem.text
            
            elif tag == 'page':
                page_count += 1
                if current_text:
                    cleaned = clean_wikitext(current_text)
                    sents = split_sentences(cleaned)
                    
                    for s in sents:
                        if is_valid_gurmukhi_sentence(s):
                            if s not in unique_sentences:
                                unique_sentences.add(s)
                                
                current_text = None
                elem.clear() # Free memory
                
                if page_count % 1000 == 0:
                    logger.info(f"Processed {page_count} pages. Collected {len(unique_sentences)} sentences.")
    
    
    # Write to output
    logger.info(f"Writing {len(unique_sentences)} sentences to {out_file}...")
    with open(out_file, 'w', encoding='utf-8') as f:
        for s in unique_sentences:
            f.write(s + "\n")
            
    return len(unique_sentences)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wiki", default="pawiki")
    parser.add_argument("--dump_date", default="latest")
    parser.add_argument("--out_txt", default="data/raw/punjabi_gurmukhi.txt")
    parser.add_argument("--min_sentences", type=int, default=5000)
    args = parser.parse_args()
    
    out_path = Path(args.out_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # determine URL
    url = WIKI_DUMP_URL_TEMPLATE.format(wiki=args.wiki, date=args.dump_date)
    dump_filename = f"{args.wiki}-{args.dump_date}-pages-articles.xml.bz2"
    local_dump_path = out_path.parent / dump_filename
    
    # Download
    if not local_dump_path.exists():
        try:
            download_file(url, local_dump_path)
        except Exception as e:
            logger.error(f"Download failed: {e}")
            logger.info("Trying multistream version...")
            url = url.replace("pages-articles.xml.bz2", "pages-articles-multistream.xml.bz2")
            local_dump_path = out_path.parent / f"{args.wiki}-{args.dump_date}-pages-articles-multistream.xml.bz2"
            download_file(url, local_dump_path)
    else:
        logger.info(f"Dump file exists at {local_dump_path}, skipping download.")
        
    # Process
    try:
        count = stream_process_dump(local_dump_path, args.out_txt, args.min_sentences)
        
        # Stats
        stats = {
            "source": args.wiki,
            "dump_date": args.dump_date,
            "total_sentences": count
        }
        stats_path = str(out_path).replace('.txt', '.stats.json')
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=4)
            
        print(f"SUCCESS: Extracted {count} sentences.")
        
        if count < args.min_sentences:
            logger.error(f"FAILED: Extracted count {count} < minimum {args.min_sentences}")
            # We don't delete the file, maybe user wants partial data, but we exit non-zero
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main()
