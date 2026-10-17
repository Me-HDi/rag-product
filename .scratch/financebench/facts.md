# FinanceBench open-source dataset — facts

- questions file: C:\Users\mehdi\projects\rag-product\.scratch\financebench\financebench_open_source.jsonl
- doc info file: C:\Users\mehdi\projects\rag-product\.scratch\financebench\financebench_document_information.jsonl
- pdf list file: C:\Users\mehdi\projects\rag-product\.scratch\financebench\pdfs_list.txt (368 entries)

## (a) Row counts and record keys

- Number of questions: 150
- Question record keys (11): ['answer', 'company', 'dataset_subset_label', 'doc_name', 'domain_question_num', 'evidence', 'financebench_id', 'justification', 'question', 'question_reasoning', 'question_type']
- First question record keys (in file order): ['financebench_id', 'company', 'doc_name', 'question_type', 'question_reasoning', 'domain_question_num', 'question', 'answer', 'justification', 'dataset_subset_label', 'evidence']
- Number of document_information rows: 361
- document_information first-record keys (in file order): ['doc_name', 'company', 'gics_sector', 'doc_type', 'doc_period', 'doc_link']
- document_information key union across rows (6): ['company', 'doc_link', 'doc_name', 'doc_period', 'doc_type', 'gics_sector']

## (b) question_type distribution

- `domain-relevant`: 50
- `metrics-generated`: 50
- `novel-generated`: 50
- TOTAL: 150

## (c) evidence[] analysis

- Questions with empty/missing evidence: 0 (all questions have non-empty evidence)
- Evidence entry key union: ['doc_name', 'evidence_page_num', 'evidence_text', 'evidence_text_full_page']
- All evidence doc_names equal the question top-level doc_name: True
- Questions whose evidence spans >1 distinct doc_name: 0

## (d) evidence_page_num stats

- Evidence entries total: 189
- Global min evidence_page_num: 0
- Global max evidence_page_num: 303
- Count of evidence_page_num == 0: 6
- Top-level document with most questions: AMD_2022_10K (7 questions)
- evidence_page_num distribution for AMD_2022_10K (page: count):
  3: 1, 11: 1, 42: 2, 47: 1, 55: 1, 57: 1
  -> range 3..57 within this doc; globally min page = 0 (6 evidence entries at page 0) => pages are 0-indexed

## (e) Greedy document selection

- pick  1: BOEING_2022_10K  (+7 questions, cumulative 7)
- pick  2: AMERICANEXPRESS_2022_10K  (+7 questions, cumulative 14)
- pick  3: AMD_2022_10K  (+7 questions, cumulative 21)
- pick  4: PEPSICO_2022_10K  (+5 questions, cumulative 26)
- pick  5: ULTABEAUTY_2023Q4_EARNINGS  (+4 questions, cumulative 30)
- pick  6: AMCOR_2023_10K  (+4 questions, cumulative 34)
- pick  7: VERIZON_2022_10K  (+3 questions, cumulative 37)
- pick  8: Pfizer_2023Q2_10Q  (+3 questions, cumulative 40)
- pick  9: PFIZER_2021_10K  (+3 questions, cumulative 43)
- pick 10: MGMRESORTS_2022Q4_EARNINGS  (+3 questions, cumulative 46)
- pick 11: JOHNSON_JOHNSON_2023_8K_dated-2023-08-30  (+3 questions, cumulative 49)
- pick 12: JOHNSON_JOHNSON_2022_10K  (+3 questions, cumulative 52)
- pick 13: CVSHEALTH_2022_10K  (+3 questions, cumulative 55)
- pick 14: BESTBUY_2024Q2_10Q  (+3 questions, cumulative 58)
- pick 15: BESTBUY_2023_10K  (+3 questions, cumulative 61)
- pick 16: AES_2022_10K  (+3 questions, cumulative 64)
- pick 17: 3M_2023Q2_10Q  (+3 questions, cumulative 67)
- pick 18: 3M_2022_10K  (+3 questions, cumulative 70)
- pick 19: VERIZON_2021_10K  (+2 questions, cumulative 72)
- pick 20: ULTABEAUTY_2023_10K  (+2 questions, cumulative 74)

- Cumulative covered (top-level doc_name) after 20 picks: 74 of 150
- Wrote final 20 docs to C:\Users\mehdi\projects\rag-product\.scratch\financebench\docs_20_candidate.txt

- Eval-set size at 15 docs (questions whose ALL needed docs ⊆ selected 15): 61
- Eval-set size at 18 docs (questions whose ALL needed docs ⊆ selected 18): 70
- Eval-set size at 20 docs (questions whose ALL needed docs ⊆ selected 20): 74
- Eval-set size at 25 docs (questions whose ALL needed docs ⊆ selected 25): 84
- Eval-set size at 30 docs (questions whose ALL needed docs ⊆ selected 30): 94

- Distinct needed docs overall (top-level ∪ evidence docs): 84

## (f) doc_name ↔ pdf filename matching

- Distinct doc_names in questions: 84; in document_information: 360; pdf files: 368
- Question doc_names with NO '<doc_name>.pdf' in pdfs/: 0
- document_information doc_names with NO matching pdf: 0
- pdfs with no matching doc_name (in either file): 8 first 10: ['ADOBE_2022Q2_10Q', 'AMCOR_2022_8K_2022-04-26', 'AMCOR_2022_8K_2022-07-01', 'BLOCK_2022_8K_dated-2022-01-28', 'BOSTONPROPERTIES_2015_10K', 'FOOTLOCKER_2022_10Q', 'ULTABEAUTY_2023Q1_EARNINGS', 'ULTABEAUTY_2023Q2_EARNINGS']

## (g) doc types and patterns

- document_information doc_type counts: `10k`: 269, `8k`: 30, `Earnings`: 29, `10q`: 27, `10k_annualreport`: 6
- doc_name suffix patterns (document_information): `*_10K`: 269, `OTHER:10Q`: 27, `OTHER:EARNINGS`: 25, `*_annualreport`: 6, `*_8K_dated-2023-08-16`: 2, `OTHER:8K`: 2, `*_8K_dated-2021-07-21`: 1, `*_8K_dated-2022-04-26`: 1, `*_8K_dated-2022-05-20`: 1, `*_8K_dated-2022-07-01`: 1, `*_8K_dated-2022-11-22`: 1, `*_8K_dated-2023-01-04`: 1, `*_8K_dated-2023-01-19`: 1, `*_8K_dated-2023-02-10`: 1, `*_8K_dated-2023-03-01`: 1, `*_8K_dated-2023-04-12`: 1, `*_8K_dated-2023-04-24`: 1, `*_8K_dated-2023-05-05`: 1, `*_8K_dated-2023-05-25`: 1, `*_8K_dated-2023-05-30`: 1, `*_8K_dated-2023-06-07`: 1, `*_8K_dated-2023-08-09`: 1, `*_8K_dated-2023-08-23`: 1, `*_8K_dated-2023-08-24`: 1, `*_8K_dated-2023-08-30`: 1, `*_8K_dated-2023-09-12`: 1, `*_8K_dated-2023-09-18`: 1, `*_8K_dated_2022-08-19`: 1, `*_8K_dated_2023-02-21`: 1, `*_EARNINGS-dated-2023-06-01`: 1, `*_EARNINGS-dated-2023-07-27`: 1, `*_EARNINGS_dated-2023-05-04`: 1, `*_EARNINGS_dated-2023-05-31`: 1, `OTHER:dated-2023-01-06`: 1, `OTHER:dated-2023-02-13`: 1, `OTHER:dated-2023-08-14`: 1
- doc_name suffix patterns (question doc_names): `*_10K`: 64, `OTHER:10Q`: 8, `OTHER:EARNINGS`: 6, `*_8K_dated-2022-05-20`: 1, `*_8K_dated-2022-07-01`: 1, `*_8K_dated-2023-05-05`: 1, `*_8K_dated-2023-05-30`: 1, `*_8K_dated-2023-08-30`: 1, `*_8K_dated_2022-08-19`: 1
- Distinct companies in document_information: 40
- Distinct companies in questions: 32
- doc_period range (document_information): 2015..2024 distinct years: 10
- Docs per company: max=14 (Best Buy), median-ish sample: ('Costco', 13), min=('American Express', 1)
- Companies with multiple docs (multiple years): 39 of 40

## (h) Sample questions

### Sample (evidence_page_num == 0)
- financebench_id: financebench_id_00941
- question_type: domain-relevant
- question: Which debt securities are registered to trade on a national securities exchange under 3M's name as of Q2 of 2023?
- answer: Following debt securities registered under 3M's name are listed to trade on the New York Stock Exchange: -1.500% Notes due 2026 (Trading Symbol: MMM26) -1.750% Notes due 2030 (Trading Symbol: MMM30) -...
- doc_name: 3M_2023Q2_10Q
- evidence entries: 1
  - evidence[0]: page_num=0, doc=3M_2023Q2_10Q, evidence_text=Title of each class Trading Symbol(s) Name of each exchange on which registered Common Stock, Par Value $.01 Per Share MMM New York Stock Exchange MMM Chicago Stock Exchange, Inc. 1.500% Notes due 202...
            evidence_text_full_page chars: 3022

### Sample (mid-range page 51 (median of all evidence pages))
- financebench_id: financebench_id_00799
- question_type: domain-relevant
- question: Has AMCOR's quick ratio improved or declined between FY2023 and FY2022? If the quick ratio is not something that a financial analyst would ask about a company like this, then state that and explain wh...
- answer: The quick ratio has slightly improved from 0.67 times to 0.69 times between FY 2023 and FY 2022.(3.4% jump)
- doc_name: AMCOR_2023_10K
- evidence entries: 1
  - evidence[0]: page_num=51, doc=AMCOR_2023_10K, evidence_text=Amcor plc and Subsidiaries Consolidated Balance Sheets ($ in millions, except share and per share data) As of June 30, 2023 2022 Assets Current assets: Cash and cash equivalents $ 689  $ 775  Trade re...
            evidence_text_full_page chars: 2109

### Sample (>1 evidence entries)
- financebench_id: financebench_id_00499
- question_type: domain-relevant
- question: Is 3M a capital-intensive business based on FY2022 data?
- answer: No, the company is managing its CAPEX and Fixed Assets pretty efficiently, which is evident from below key metrics: CAPEX/Revenue Ratio: 5.1% Fixed assets/Total Assets: 20% Return on Assets= 12.4%
- doc_name: 3M_2022_10K
- evidence entries: 3
  - evidence[0]: page_num=47, doc=3M_2022_10K, evidence_text=3M Company and Subsidiaries Consolidated Statement of Income Years ended December 31 (Millions, except per share amounts) 2022 2021 2020 Net sales $ 34,229 $ 35,355 $ 32,184
            evidence_text_full_page chars: 1434
  - evidence[1]: page_num=49, doc=3M_2022_10K, evidence_text=3M Company and Subsidiaries Consolidated Balance Sheet At December 31 (Dollars in millions, except per share amount) 2022 2021 Assets Current assets Cash and cash equivalents $ 3,655 $ 4,564  Marketab...
            evidence_text_full_page chars: 2069
  - evidence[2]: page_num=51, doc=3M_2022_10K, evidence_text=3M Company and Subsidiaries Consolidated Statement of Cash Flows Years ended December 31 (Millions) 2022 2021 2020 Cash Flows from Operating Activities Net income including noncontrolling interest $ 5...
            evidence_text_full_page chars: 2596

