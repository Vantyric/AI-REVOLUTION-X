# v0.6 audit of historic results

| Stage | Matched measured result | Decision |
|---|---|---|
| v0.1 initial adapter | 8/8 base vs 5/8 adapter on smoke | Reject |
| v0.2 final adapter | 159/176 base vs 0/176 strict heldout, 8/8 vs 2/8 smoke | Reject |
| v0.2 step 20 | 159/176 vs 151/176 heldout | Reject |
| v0.3 | 172/184 vs 172/184, smoke 8/8 for both | No demonstrated gain |
| v0.4 | 29/160 vs 29/160 Python, 172/184 retention for both | No demonstrated gain |
| v0.5 | B step 40 improved new dev from 1/48 to 4/48 while legacy Python dropped 29/160 to 23/160 | Reject |

v0.5 found the installed default loss accidentally included the first padding
position. The cached converted template also inserted an empty thinking block
on training turns. The corrected assistant-only mask and the upstream-style
text renderer continue in v0.6. Validation now refuses incomplete last batches.
The unchanged historic comparison remains in its original reports. v0.6 records
the base and adapters in the same decoding regime. Group-level uncertainty
accounts for the paired bilingual prompts. The new target is routing and
abstention in English and Iraqi Arabic, selected to test a bounded learned skill.
The v0.5 runnable source snapshot is tagged at commit bdeb0ca by
`safety/pre-v06-bdeb0ca`.
