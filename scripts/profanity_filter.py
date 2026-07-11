import re
import os
import argparse

# ONLY the worst words - slurs, explicit sexual content, extreme hate speech
# Mild words (damn, hell, crap, ass, etc.) are intentionally left out
BAD_WORDS = [
    # Racial/ethnic slurs
    "nigger", "nigga", "chink", "spic", "kike", "wetback", "gook",
    "coon", "raghead", "towelhead", "cracker", "honky",
    # Explicit sexual
    "fuck", "fucker", "fucking", "fucked", "motherfucker", "motherfucking",
    "cunt", "pussy", "cock", "dick", "penis", "vagina", "asshole",
    "bitch", "whore", "slut", "hoe",
    "porn", "pornography", "blowjob", "handjob", "cumshot", "cum",
    "anal", "orgasm", "erection", "masturbat",
    # Extreme violence/hate
    "faggot", "fag", "dyke", "tranny",
    "retard", "retarded",
]

def contains_bad_word(line, bad_words):
    """Check if line contains any bad word using whole-word matching."""
    line_lower = line.lower()
    for word in bad_words:
        # Use word boundary to avoid false positives
        # e.g. "classic" should not match "ass"
        pattern = r'\b' + re.escape(word) + r'\b'
        if re.search(pattern, line_lower):
            return True
    return False

def filter_file(input_path, output_path, bad_words):
    kept = 0
    removed = 0

    with open(input_path, 'r', encoding='utf-8', errors='replace') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            if contains_bad_word(line, bad_words):
                removed += 1
            else:
                fout.write(line)
                kept += 1

    total = kept + removed
    print(f"\n{'='*50}")
    print(f"File: {os.path.basename(input_path)}")
    print(f"  Total lines:   {total:,}")
    print(f"  Kept:          {kept:,}")
    print(f"  Removed:       {removed:,}")
    print(f"  Removal rate:  {removed/total*100:.2f}%")
    print(f"  Output:        {output_path}")
    return kept, removed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', required=True, help='Directory with phase txt files')
    parser.add_argument('--output_dir', required=True, help='Directory for filtered output')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Only filter the 14M files
    target_files = [
        'infant_14M_v3.txt',
        'toddler_14M_v3.txt',
        'child_14M_v3.txt',
    ]

    total_kept = 0
    total_removed = 0

    for fname in target_files:
        input_path = os.path.join(args.input_dir, fname)
        # Output filename: infant_14M_v3_filtered.txt
        out_fname = fname.replace('.txt', '_filtered.txt')
        output_path = os.path.join(args.output_dir, out_fname)

        if not os.path.exists(input_path):
            print(f"WARNING: {input_path} not found, skipping.")
            continue

        k, r = filter_file(input_path, output_path, BAD_WORDS)
        total_kept += k
        total_removed += r

    print(f"\n{'='*50}")
    print("OVERALL SUMMARY")
    print(f"  Total kept:    {total_kept:,}")
    print(f"  Total removed: {total_removed:,}")
    print(f"  Overall rate:  {total_removed/(total_kept+total_removed)*100:.2f}%")
    print(f"{'='*50}")

if __name__ == '__main__':
    main()
