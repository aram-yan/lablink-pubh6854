# Retrieval error analysis

## Scope and counts

All 673 misses were annotated (100% coverage), with one row per unique itemid, sorted by itemid, in `annotations/error_labels_retrieval.tsv`. 
Counts below use `error_category`. Share is the percentage out of 673, which is taken from the aritfact description. 
Examples compare the reference (gold) LOINC code with the top-ranked retrieved code.

| Category | n | Share |
| --- | ---: | ---: |
| Same test, different name | 344 | 51% |
| Right test, different sample | 133 | 20% |
| Right test and sample, wrong kind of result | 77 | 11% |
| Hospital name is too cryptic | 50 | 7% |
| not_in_catalog | 31 | 5% |
| unclear | 19 | 3% |
| gold_doubtful | 19 | 3% |
| **Total** | **673** | **100.00%** |

## Analysis by category

### synonym (Right test differnt name)

Synonym errors are the largest category, iincluding 344 (approximated) misses (51%). Local test names, abbreviations, and alternate names may not align with the terminology used in the LOINC catalog. 
Examples:
1) itemid `50978` (Rapamycin) has the gold code `29247-4` for sirolimus in blood, but the top result was `47395-9` for kanamycin in serum or plasma. 
2) itemid `50986` (tacroFK) has the gold code `11253-2` for tacrolimus in blood, but the top result was `9359-1` for tacrine in serum or plasma. 

Both correct codes were identified and retrieved, but ranked relatively low (ninth and fifteenth).

**Stage: retrieval**, by improving synonym dictionaries, abbreviation expansion, and standardization of test names, with reranking also useful when the correct candidate is already retrieved.

### specimen (Right test, different sample)

Specimen errors make up 133 misses (20%). A retrieved code may identify the correct analyte but use a different (or more specifice) specimen than the reference. 
Examples:
1) itemid `50867` (Amylase) maps to `1798-8`, amylase in serum or plasma, whereas the top result was `76630-3`, amylase in blood. 
2) itemid `50811` (Hemoglobin) maps to `718-7`, hemoglobin in blood, but the top result was `54289-4`, hemoglobin in blood from a blood product unit. 

The correct codes were ranked seventh and thirty-seventh.

**Stage: reranker**, by prioritizing specimen compatibility using available specimen metadata and expanding specimen mappings to account for differences between hospital records and LOINC terminology.

### axis (Right test and sample, wrong kind of result)

Axis errors account for 77 misses (11%). The retrieved code describes a similar test/specimen with a differing LOINC attribute like the property or method. 

Examples:

1) itemid `50852` (% Hemoglobin A1c) has the gold code `4548-4`, hemoglobin A1c relative to total hemoglobin in blood, but the top result `4549-2` notes electrophoresis. 
2) itemid `50901` (Centromere) has the gold code `16137-2` for centromere antibody presence in serum, but the top result `8068-9` measures antibody units per volume. 

The reference codes ranked seventh and tenth.

**Stage: reranker**, by comparing measurement properties, methods, and other LOINC attributes with the available local test metadata rather than relying only on similarity between analytes.

### cryptic (Hospital name is too cryptic)

Cryptic labels account for 50 misses (7%). 

Short or institution-specific names can be difficult to interpret without additional context. 

Examples: 
1) itemid `52278` (Other) maps to `75374-9`, "Other cells/Leukocytes", but the top result was `48035-0`, Hemoglobin presence in cerebropsinal fluid.
    4 additional records of "Other" were recorded, with varying specimens, leaving test name open to vague interpretation. 
2) Itemid `51144` (Bands) maps to `26508-2`, band form neutrophils relative to leukocytes in blood, but the top result was `48422-0`, oligoclonal bands in serum or plasma. 

52278 was ranked 27th, and the second had no gold code.

**Stage: LLM**, by using specimen, laboratory category, and other available context to expand ambiguous labels before retrieval, with human review when further context is needed.

### not_in_catalog

Catalog coverage errors account for 31 misses (5%). 

In these rows, the reference code is absent from the retrieval catalog.
Examples:
1) itemid `50819` (PEEP) has the gold code `20077-4` for positive end expiratory pressure setting on a ventilator, but the top result was `105906-2` for blood presence in urine. 
2) Itemid `50954` (Lactate Dehydrogenase (LD)) has the gold code `2532-0` for lactate dehydrogenase in serum or plasma, but the top result was `2535-3`, a method-specific lactate dehydrogenase 1 measurement. 

**Stage: retrieval**, by expanding catalog coverage where appropriate - if a code is out of scope, the system should skip rather than force a match.

### unclear

Unclear errors account for 19 misses (3%). 
These cases were not able to be confidently assigned to anspecific error category, and the underlying cause cannot be assumed from the top result alone. 

Examples: 
1) itemid `51061` (Bicarbonate, Stool) has the gold code `22735-5` for bicarbonate in specimen, but the top result was `113803-1` for chlordiazepoxide in stool
    The artifact shows that all categories were mismatched in the system guess. 
2) Itemid `50981` (Salicylate) has the gold code `4024-6` for Salicylates mass/volume in serum or plasma, but the top result was `80963-2` for Salicylates free mass/volume by in serum or plasma. 
    Though most matched, included the name, the systems first guess was notated incorrect.  

**Stage: human review**, to establish the most likely reason and decide whether additional metadata or pipeline changes are needed.

### gold_doubtful

Doubtful gold mappings account for 19 misses (3%). 

The reviewer questioned the reference mapping, so these cases can't automatically be treated as confirmed missed retirvals. 

Examples:
1) itemid `50895` (Calculated TBG) has the gold code `3027-0` for the thyroxine/thyroxine-binding globulin mass ratio, while the top result was `1000-9` for DBG antibody presence in serum or plasma from a blood product unit. 
    The reviewer noted uncertainty about whether this was the same test. 
2) itemid `51141` (APT Test) has the gold code `4632-6` for hemoglobin F presence by alkali denaturation, while the top result was `13058-3` for aPTT in platelet poor plasma by coagulation assay. 
    The reviewer noted uncertainty about whether this was the same test.  

**Stage: human review**, verify the original test definition and correct the reference mapping before using these cases to guide model changes.

## Implications and limitations

Synonym, specimen, and axis errors together account for 554 of 673 misses (82.32%), suggesting that terminology standardization and metadata ranking are the top priorities. 
The categories are reviewer-assigned and can overlap, and be susceptible to human error. For example, 35 rows have `gold_in_catalog=False`, but only 31 were assigned `not_in_catalog` (two were labeled `synonym`, one `specimen`, and one `unclear`). 
Counts preserve the recorded annotations rather than overriding these decisions. These shares describe the annotated misses, not the error rate across all queries, and the proposed fixes need evaluation before their impact can be quantified.

## Review Agreement
Reviewer agreement was low, with agreement on only 7 of the 50 calibration items (14%) and a Cohen's kappa of −0.014, indicating agreement below what would be expected by chance. This highlights the subjectivity and overlap between error categories, and a real world issue pertaining to LOINC codes. To ensure consistency, this analysis uses Isabel's annotations throughout.

## Error categories in retrieval and reranking 

The reranker resolved 178/673 retrieval misses (26.45%), with 495 unsolved. Reranking also did introduced 79 new misses, which resulted in 574 total misses after reranking and a net reduction of 99 misses. The new misses are excluded from the category specific analysis because they were not part of the original retrieval misses.

| Category | Retrieval misses | Rerank misses (labeled) | Fixed | Still missing | Fix rate |
|---|---:|---:|---:|---:|---:|
| synonym | 344 | 255 | 89 | 255 | 25.87% |
| specimen | 133 | 99 | 34 | 99 | 25.56% |
| axis | 77 | 44 | 33 | 44 | 42.86% |
| cryptic | 50 | 42 | 8 | 42 | 16.00% |
| not_in_catalog | 31 | 31 | 0 | 31 | 0.00% |
| gold_doubtful | 19 | 18 | 1 | 18 | 5.26% |
| unclear | 19 | 6 | 13 | 6 | 68.42% |
| **Total** | **673** | **495** | **178** | **495** | **26.45%** |

### synonym

Reranking resolved 89/344 synonym misses (25.87%), and had the largest absolute reduction. Out of the 255 remaining misses, 153 did not have the gold code within the top 50. This suggests that improved synonym recognition is needed. 

### specimen

Reranking resolved 34/133 specimen misses (25.56%), which suggests that it may help distinguish between specimen types. 

### axis

Reranking resolved 33/77 axis misses (42.86%), which is relatively strong improvement in this category. Of the 44 remaining misses, 34 have the gold code within the top 50.

### cryptic

Reranking resolved 8/50 cryptic misses (16%). Out of the unresolved, 34 lack the gold code within the top 50 and  could not be resolved by reranking. The remaining 42 unresolved cryptic items support keeping a human-in-the-loop step when hospital labels provide insufficient context.

### not_in_catalog

Reranking resolved 0/31 misses labeled not_in_catalog because the reference codes are absent from the retrieval catalog. 

### unclear

Reranking resolved 13/19 unclear misses (68.42%), which is the highest proportional improvement. Out of the 6 remaining misses, 5 lack the gold code.
