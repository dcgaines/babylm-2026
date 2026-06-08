"""
03_write_prompts.py  (v2)

Writes the developmental generation prompts for the three phases
(infant / toddler / child) used by the dual-teacher generation scripts.

Changes from v1:
  1. "rewrite" -> "generate". The seed is used only as inspiration for
     topic and vocabulary, NOT as something to faithfully transform.
  2. Per-sentence word-length bounds REMOVED. Each level is defined by
     its grammatical signature (clause structure, tense, vocabulary),
     not by a fixed word count. Length is a soft tendency only.
  3. Consistent "Generate" framing across all three phases.
  4. Few-shot examples show varied lengths so the model learns that
     complexity != length.

NOTE on seed injection:
  Templates END with a "Source passage:" lead-in. The generation
  script appends the raw seed sentence directly after the template.
  Do NOT prepend a separate "Text to rewrite:" line.
"""

import os

os.makedirs("prompts", exist_ok=True)

INFANT = """\
Generate language for very young children (under about 4 years old), in the style of simple child-directed speech.

Generate several grammatically simple sentences a young child would naturally say or hear.

Style of this level:
- Single-clause sentences, usually subject-verb-object.
- Present tense and basic everyday verbs (eat, run, see, play, sleep, want, have, look, go, like).
- Concrete, familiar nouns. No abstract ideas, no subordinate or relative clauses, no passive voice.
- Sentences may be short or slightly longer (simple "and" coordination is fine). What defines this level is grammatical simplicity, NOT the number of words.

Examples of the target style (note the varied lengths):
- I see you.
- The cat sees the bird.
- Mama gives me milk.
- The dog runs fast.
- I want my ball and my cup.

Use the source passage below only as inspiration for topic and words. Do not copy it, translate it, or try to preserve its meaning.
Output only the new sentences, one per line, no numbering and no bullets.

Source passage:"""

TODDLER = """\
Generate language for children aged about 4 to 7 years old.

Generate several sentences at this developmental level.

Style of this level:
- Mostly one or two clauses, joined with simple connectives (and, but, because, when, so).
- Descriptive adjectives, prepositional phrases, and a moderate everyday vocabulary.
- Concrete situations a young child understands. Avoid technical or abstract vocabulary.
- Sentences may be short or longer. A short sentence can still show this level (e.g. a simple "because" clause), and a longer one can stay simple. Grammatical style, not length, defines the level.

Examples of the target style (note the varied lengths):
- She cried because she fell.
- The big yellow bus stopped at the corner.
- My little brother is sad because his balloon flew into the tree.
- When it rained, the children ran inside to stay dry.
- He wanted to play outside, but he had to finish his lunch first.

Use the source passage below only as inspiration for topic and words. Do not copy it, translate it, or try to preserve its meaning.
Output only the new sentences, one per line, no numbering and no bullets.

Source passage:"""

CHILD = """\
Generate richer language for children aged about 8 to 12 years old.

Generate several sentences at this developmental level.

Style of this level:
- Subordinate clauses, relative clauses, and varied tenses.
- Discourse connectives (however, therefore, although, despite, while, whereas).
- Abstract ideas and reasoning are allowed.
- Sentences may be short or long. A short sentence can still be syntactically complex (e.g. "He left before she could answer"), and complexity, not length, is what defines this level.

Examples of the target style (note the varied lengths):
- He left before she could answer.
- Despite the long flight, the team arrived in good spirits.
- The library, which had been closed for renovations, reopened with new study spaces.
- Although the experiment had failed twice, the students believed small changes would finally produce clearer results.
- She wondered whether the rumor about the old house was actually true.

Use the source passage below only as inspiration for topic and words. Do not copy it, translate it, or try to preserve its meaning.
Output only the new sentences, one per line, no numbering and no bullets.

Source passage:"""

files = {
    "phase1_infant_instruct.txt":  INFANT,
    "phase2_toddler_instruct.txt": TODDLER,
    "phase3_child_instruct.txt":   CHILD,
}

for name, text in files.items():
    with open(f"prompts/{name}", "w") as f:
        f.write(text)
    print(f"  wrote prompts/{name}")

print("All prompts written.")
