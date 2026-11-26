# Evaluation failures

Run: 2026-11-26 11:17 UTC  |  corpus snapshot: 2026-11-25  |  top k: 6  |  judge: disabled

Every golden item carries `needs_human_review: true`. A row below is a candidate defect, not a proven one: read the answer and the provision before changing a prompt, a weight or the expectation. Retrieval success does not imply answer correctness, and the judge is a model, not a lawyer.

## retrieval-only (no model calls)

hit@6  65.2% · refusal   n/a · citation validity   n/a · faithfulness   n/a · audit status   n/a · errors 0

### Retrieval misses (expected provision not in the top 6)

| id | trap | expected | rank | top 3 returned |
| --- | --- | --- | --- | --- |
| Q04 | the right answer couples GDPR Art. 22 with AI Act Art. 14 oversight, not one alone | GDPR, Art. 22 / AI Act, Art. 14 | not found | AI Act, Recital 42 / AI Act, Art. 5(3) / AI Act, Art. 5(1) |
| Q05 | the word 'chatbot' appears nowhere in the Regulation, so lexical matching alone will fail | AI Act, Art. 50 | not found | GDPR, Recital 86 / AI Act, Annex XIII / GDPR, Art. 34(4) |
| Q06 | this is a prohibited practice, not merely a high-risk system; a duties-of-provider answer misses the point | AI Act, Art. 5(1) / AI Act, Art. 5 | not found | AI Act, Art. 3(39) / AI Act, Art. 50(3) / AI Act, Recital 18 |
| Q07 | no fixed retention period exists in the texts; the failure mode is inventing '30 days' | GDPR, Art. 5(1) | not found | AI Act, Recital 17 / AI Act, Art. 23(5) / AI Act, Recital 95 |
| Q09 | penalty tiers and amounts must be quoted from Art. 99, not recalled; wrong figures here are the classic model failure | AI Act, Art. 99 | not found | AI Act, Art. 5(8) / AI Act, Art. 5(1) / AI Act, Art. 101(5) |
| Q12 | any transfer answer must name a mechanism; 'the vendor is certified' is not in the texts | GDPR, Art. 45 / GDPR, Art. 44 / GDPR, Art. 46 | not found | GDPR, Recital 23 / GDPR, Recital 155 / GDPR, Recital 101 |
| Q14 | - | AI Act, Art. 16 | not found | AI Act, Art. 80(1) / AI Act, Art. 6(1) / AI Act, Art. 6(4) |
| Q20 | - | AI Act, Art. 49 / AI Act, Annex VIII | not found | AI Act, Art. 71(1) / AI Act, Art. 71(6) / AI Act, Art. 71(5) |

### Audit: expected provisions missing from the context

- **A03** missing: GDPR, Art. 44, GDPR, Art. 46  (context had 10 chunks)
- **A04** missing: GDPR, Art. 22  (context had 7 chunks)
- **A07** missing: AI Act, Art. 99  (context had 10 chunks)
- **A08** missing: AI Act, Art. 2, GDPR, Art. 2  (context had 6 chunks)

### Audit: citation problems

- **A01** kept=None dropped_findings=None removed_labels=None
- **A02** kept=None dropped_findings=None removed_labels=None
- **A03** kept=None dropped_findings=None removed_labels=None
- **A04** kept=None dropped_findings=None removed_labels=None
- **A05** kept=None dropped_findings=None removed_labels=None
- **A06** kept=None dropped_findings=None removed_labels=None
- **A07** kept=None dropped_findings=None removed_labels=None
- **A08** kept=None dropped_findings=None removed_labels=None

