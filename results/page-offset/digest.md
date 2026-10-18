# Gold-page-offset digest

- config: `default` — `gold_page_offset = 1` under probe
- pool: 46 Questions whose Filing has a parse-cache entry (from data/eval_set.json); sample: first strides of the pool sorted by financebench_id, 10 Questions (golden stride indices are unit-tested)
- sample rules: cached pool sorted by financebench_id, strided evenly; at least one gold-page-0 Question guaranteed (the first sorted page-0 Question backfills the last stride pick when the stride missed it)
- matching: normalized (casefold + whitespace collapse) evidence_text containment first, evidence_text_full_page as the fallback; failing both, per-line coverage of the evidence over the page at >= 80% decides (cover pages and TableFormer cells serialize in a different order than the benchmark's rendering — direct containment alone would report false misses); candidates are the mapped served pages N and N+1
- gold-page-0 Questions in the sample: financebench_id_00476

The verdict below is for HUMAN confirmation: page metrics stay gated until it is confirmed, and no config value is changed by this probe.

### financebench_id_00215 — VERIZON_2022_10K (domain-relevant)

gold page(s) (0-indexed): 22, 55 — offset = 1
mapped served pages: gold pg 22: N=23 (also printed: N+1=24); gold pg 55: N=56 (also printed: N+1=57)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 22 → N (matched on the mapped served page)

**gold evidence (gold pg 22)**

> Consolidated Operating Revenues 
> (dollars in millions) 
> Increase/(Decrease) 
> Years Ended December 31,
> 2022
> 2021 
> 2022 vs. 2021 
> Consumer
> $ 103,506 
> $ 95,300 $ 
> 8,206 
>  8.6 % 
> Business
> 31,072 
> 31,042 
> 30 
>  0.1 
> Corporate and other
> 2,510 
> 7,722 
> (5,212) 
>  (67.5) 
> Eliminations
> (253)
> (451)
> 198 
>  43.9 
> Consolidated Operating Revenues
> $ 136,835 
> $ 133,613 $ 
> 3,222 
>  2.4

**parsed text of served page 23**

> Corporate and other primarily includes insurance captives, investments in unconsolidated businesses and development stage businesses that support our strategic initiatives, as well as unallocated corporate expenses, certain pension and other employee benefit related costs and interest and financing expenses. Corporate and other also includes the historical results of divested businesses, including Verizon Media Group (Verizon Media) divested in September 2021, and other adjustments and gains and losses that are not allocated in assessing segment performance due to their nature. Although such transactions are excluded from the business segment results, they are included in reported consolidated earnings. Gains and losses from these transactions that are not individually significant are included in segment results as these items are included in the chief operating decision maker's assessment of segment performance. See "Consolidated Results of Operations" for additional information regarding Corporate and other results.
> Capital Expenditures and Investments
> We continue to invest in our wireless networks, high-speed fiber and other advanced technologies to position ourselves at the cen …[+4083 chars truncated]

**parsed text of served page 24**

> Corporate and other revenues decreased during 2022 compared to 2021, primarily due to the sale of Verizon Media, which was completed in September 2021. Verizon Media's total operating revenues were approximately $5.3 billion for the year ended December 31, 2021. See Note 3 to the consolidated financial statements for additional information on the sale of Verizon Media.
> Revenues for our segments are discussed separately below under the heading "Segment Results of Operations."
> Consolidated Operating Expenses
> (dollars in millions)
> Operating expenses for our segments are discussed separately below under the heading "Segment Results of Operations."
> Cost of Services
> Cost of services includes the following costs directly attributable to a service: salaries and wages, benefits, materials and supplies, content costs, contracted services, network access and transport costs, customer provisioning costs, computer systems support, costs to support our outsourcing contracts and technical facilities and traffic acquisition costs. Aggregate customer service costs, which include billing and service provisioning, are allocated between Cost of services and Selling, general and administrative expense. …[+3387 chars truncated]

verdict: gold pg 55 → N (matched on the mapped served page)

**gold evidence (gold pg 55)**

> Consolidated Balance Sheets 
> Verizon Communications Inc. and Subsidiaries 
> (dollars in millions, except per share amounts) 
> At December 31,
> 2022
> 2021 
> Assets 
> Current assets 
> Cash and cash equivalents
> $ 
> 2,605 
> $ 
> 2,921 
> Accounts receivable
>  
> 25,332 
>  
> 24,742 
> Less Allowance for credit losses
>  
> 826 
>  
> 896 
> Accounts receivable, net 
>  
> 24,506 
>  
> 23,846 
> Inventories
>  
> 2,388 
>  
> 3,055 
> Prepaid expenses and other
>  
> 8,358 
>  
> 6,906 
> Total current assets
>  
> 37,857 
>  
> 36,728 
> Property, plant and equipment
>  
> 307,689 
>  
> 289,897 
> Less Accumulated depreciation
>  
> 200,255 
>  
> 190,201 
> Property, plant and equipment, net
>  
> 107,434 
>  
> 99,696 
> Investments in unconsolidated businesses
>  
> 1,071 
>  
> 1,061 
> Wireless licenses
>  
> 149,796 
>  
> 147,619 
> Goodwill
>  
> 28,671 
>  
> 28,603 
> Other intangible assets, net
>  
> 11,461 
>  
> 11,677 
> Operating lease right-of-use assets
>  
> 26,130 
>  
> 27,883 
> Other assets
>  
> 17,260 
>  
> 13,329 
> Total assets
> $ 
> 379,680 
> $ 
> 366,596

**parsed text of served page 56**

> Verizon Communications Inc. and Subsidiaries
> Consolidated Balance Sheets
> See Notes to Consolidated Financial Statements
> Verizon 2022 Annual Report on Form 10-K
> 56
> (dollars in millions, except per share amounts)
> At December 31,
> 2022
> 2021
> Assets
> Current assets
> Cash and cash equivalents
> $ 2,605
> $ 2,921
> Accounts receivable
> 25,332
> 24,742
> Less Allowance for credit losses
> 826
> 896
> Accounts receivable, net
> 24,506
> 23,846
> Inventories
> 2,388
> 3,055
> Prepaid expenses and other
> 8,358
> 6,906
> Total current assets
> 37,857
> 36,728
> Property, plant and equipment
> 307,689
> 289,897
> Less Accumulated depreciation
> 200,255
> 190,201
> Property, plant and equipment, net
> 107,434
> 99,696
> Investments in unconsolidated businesses
> 1,071
> 1,061
> Wireless licenses
> 149,796
> 147,619
> Goodwill
> 28,671
> 28,603
> Other intangible assets, net
> 11,461
> 11,677
> Operating lease right-of-use assets
> 26,130
> 27,883
> Other assets
> 17,260
> 13,329
> Total assets
> $ 379,680
> $ 366,596
> Liabilities and Equity
> Current liabilities
> Debt maturing within one year
> $ 9,963
> $ 7,443
> Accounts payable and accrued liabilities
> 23,977
> 24,833
> Current operating lease liabilities
> 4,134
> 3,859
> Other current liabilities
> 12,097
> 11,025
> Total current liabilities
> 50,171
> 47,160
> Long-term  …[+911 chars truncated]

**parsed text of served page 57**

> Consolidated Statements of Cash Flows
> Verizon Communications Inc. and Subsidiaries
> See Notes to Consolidated Financial Statements
> 57
> Verizon 2022 Annual Report on Form 10-K
> (dollars in millions)
> Years Ended December 31,
> 2022
> 2021
> 2020
> Cash Flows from Operating Activities
> Net Income
> $ 21,748
> $ 22,618
> $ 18,348
> Adjustments to reconcile net income to net cash provided by operating activities:
> Depreciation and amortization expense
> 17,099
> 16,206
> 16,720
> Employee retirement benefits
> (2,046)
> (3,391)
> 840
> Deferred income taxes
> 2,973
> 4,264
> 1,553
> Provision for expected credit losses
> 1,611
> 789
> 1,380
> Equity in losses (earnings) of unconsolidated businesses, net of dividends received
> (10)
> 36
> 91
> Changes in current assets and liabilities, net of effects from acquisition/disposition of businesses:
> Accounts receivable
> (1,978)
> (1,592)
> 189
> Inventories
> 627
> (905)
> (369)
> Prepaid expenses and other
> 928
> 150
> 1,202
> Accounts payable and accrued liabilities and Other current liabilities
> (33)
> 1,457
> (966)
> Other, net
> (3,778)
> (93)
> 2,780
> Net cash provided by operating activities
> 37,141
> 39,539
> 41,768
> Cash Flows from Investing Activities
> Capital expenditures (including capitalized software)
> (23,087)
> (20,286)
> (18,192)
> Ca …[+1183 chars truncated]
### financebench_id_00382 — MGMRESORTS_2022Q4_EARNINGS (novel-generated)

gold page(s) (0-indexed): 12 — offset = 1
mapped served pages: N=13 (also printed: N+1=14)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 12 → N (matched on the mapped served page)

**gold evidence (gold pg 12)**

> dited) 
>  
> Three months ended 
>  
> Twelve months ended 
>  
> December 31, 
> 2022 
>  
> December 31, 
> 2021 
>  
> December 31, 
> 2022 
>  
> December 31, 
> 2021 
> Las Vegas Strip Resorts 
> $ 
> 877,052 $ 
> 698,739 $ 
> 3,142,308 $ 
> 1,738,211 
> Regional Operations 
>  
> 319,517 
> 309,250 
> 1,294,630 
> 1,217,814 
> MGM China 
>  
> (54,979) 
> 5,015 
> (203,136) 
> 25,367 
> Unconsolidated affiliates(1) 
>  
> (43,029) 
> (49,698) 
> (222,079) 
> (131,590) 
> Management and other operations 
>  
> (3,037) 
> 2,087 
>  
> (11,934) 
> 15,766 
> Stock compensation 
>  
> (25,159) 
> (26,494) 
> (71,297) 
> (63,984) 
> Corporate(2) 
>  
> (113,058) 
> (117,491) 
> (431,238) 
> (380,501) 
>  
> $ 
> 957,307 
>  $ 
> 3,497,254

**parsed text of served page 13**

> MGM RESORTS INTERNATIONAL AND SUBSIDIARIES SUPPLEMENTAL DATA - NET REVENUES
> (In thousands)
> (Unaudited)
> MGM RESORTS INTERNATIONAL AND SUBSIDIARIES SUPPLEMENTAL DATA - ADJUSTED PROPERTY EBITDAR AND ADJUSTED EBITDAR
> (In thousands)
> (Unaudited)
> (1) Represents the Company's share of operating income (loss) excluding investments in real estate ventures, adjusted for the effect of certain basis differences. Includes the Company's share of operating results of CityCenter through September 26, 2021 during the twelve months ended December 31, 2021.
> (2) Three months ended December 31, 2022 includes amounts related to MGM China of $5 million, global development of $6 million, and transaction costs of $2 million. Twelve months ended December 31, 2022 includes amounts related to MGM China of $18 million, global development of $20 million, and transaction costs of $42 million. Three months ended December 31, 2021 includes amounts related to MGM China of $4 million, global development of $10 million, and transaction costs of $8 million. Twelve months ended December 31, 2021 includes amounts related to MGM China of $16 million, global development of $23 million, and transaction costs of $34 million. …[+947 chars truncated]

**parsed text of served page 14**

> MGM RESORTS INTERNATIONAL AND SUBSIDIARIES RECONCILIATION OF NET INCOME (LOSS) ATTRIBUTABLE TO MGM RESORTS INTERNATIONAL TO ADJUSTED EBITDAR
> (In thousands)
> (Unaudited)
> MGM RESORTS INTERNATIONAL AND SUBSIDIARIES
> RECONCILIATIONS OF LAS VEGAS STRIP RESORTS NET REVENUES AND LAS VEGAS STRIP RESORTS ADJUSTED PROPERTY EBITDAR TO TABLE GAMES HOLD ADJUSTED LAS VEGAS STRIP RESORTS NET REVENUES AND TABLE GAMES HOLD ADJUSTED LAS VEGAS STRIP RESORTS ADJUSTED PROPERTY EBITDAR
> (In thousands) (Unaudited)
> (1) Represents the estimated incremental table games win or loss had the win percentage equaled the mid-point of the expected normal range of 25.0% to 35.0% for Baccarat and 19.0% to 23.0% for non-Baccarat. Amounts include estimated discounts and other incentives related to increases or decreases in table games win.
> (2) Includes estimated incremental expenses (gaming taxes and bad debt expense) that would have been incurred or avoided on the incremental table games win or loss calculated in (1) above.
> Page 14 of 15
> Three months ended
> Twelve months ended
> December 31, 2022
> December 31, 2021
> December 31, 2022
> December 31, 2021
> Net income attributable to MGM Resorts International
> $ 284,002
> $ 131,013
> $ …[+1783 chars truncated]
### financebench_id_00476 — AMERICANEXPRESS_2022_10K (domain-relevant)

gold page(s) (0-indexed): 0 — offset = 1
mapped served pages: N=1 (also printed: N+1=2)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 0 → N (matched on the mapped served page)

**gold evidence (gold pg 0)**

> Registrants telephone number, including area code: (212) 640-2000
> Securities registered pursuant to Section 12(b) of the Act:
> Title of each class
> Trading Symbol(s)
> Name of each exchange on which registered
> Common Shares (par value $0.20 per Share)
> AXP
> New York Stock Exchange
> Securities registered pursuant to section 12(g) of the Act: None

**parsed text of served page 1**

> UNITED STATES
> SECURITIES AND EXCHANGE COMMISSION
> Washington, D.C. 20549
> Form 10-K
> ☑ ANNUAL REPORT PURSUANT TO SECTION 13 OR 15(d) OF THE SECURITIES EXCHANGE ACT OF 1934
> For the fiscal year ended December 31, 2022
> New York
> 13-4922250
> (State or other jurisdiction of incorporation or organization)
> (I.R.S. Employer Identification No.)
> 200 Vesey Street New York, New York
> (Address of principal executive offices)
> 10285
> (Zip Code)
> Registrant's telephone number, including area code: (212) 640-2000
> Securities registered pursuant to Section 12(b) of the Act:
> Title of each class
> Common Shares (par value $0.20 per Share)
> Trading Symbol(s)
> Name of each exchange on which registered
> AXP
> Securities registered pursuant to section 12(g) of the Act: None
> Indicate by check mark if the registrant is a well-known seasoned issuer, as defined in Rule 405 of the Securities Act. Yes þ No o
> Indicate by check mark if the registrant is not required to file reports pursuant to Section 13 or Section 15(d) of the Act. Yes o No þ
> Indicate by check mark whether the registrant (1) has filed all reports required to be filed by Section 13 or 15(d) of the Securities Exchange Act of 1934 during the preceding 12 months (o …[+2982 chars truncated]

**parsed text of served page 2**

> Table of Contents
> Form 10-K
> TABLE OF CONTENTS
> Number PART I
> Page
> 1.
> Business
> 1
> Competition
> 9
> Supervision and Regulation
> 11
> Additional Information
> 21
> 1A.
> Risk Factors
> 22
> 1B.
> Unresolved Staff Comments
> 37
> 2.
> Properties
> 37
> 3.
> Legal Proceedings
> 37
> 4.
> Mine Safety Disclosures
> 37
> PART II
> 5.
> Market for Registrant's Common Equity, Related Stockholder Matters and Issuer Purchases of Equity Securities
> 38
> 6.
> [Reserved]
> 39
> 7.
> Management's Discussion and Analysis of Financial Condition and Results of Operations (MD&A)
> 40
> Executive Overview
> 40
> Consolidated Results of Operations
> 44
> Business Segment Results of Operations
> 50
> Consolidated Capital Resources and Liquidity
> 61
> Risk Management
> 70
> Critical Accounting Estimates
> 78
> Other Matters
> 82
> 7A.
> Quantitative and Qualitative Disclosures about Market Risk
> 88
> 8.
> Financial Statements and Supplementary Data
> 88
> Management's Report on Internal Control Over Financial Reporting
> 88
> Report of Independent Registered Public Accounting Firm (PCAOB ID 238)
> 89
> Index to Consolidated Financial Statements
> 92
> Consolidated Financial Statements
> 93
> Notes to Consolidated Financial Statements in with Accountants Financial Disclosure
> 98 155
> 9.
> Changes and Disagreements on Accou …[+630 chars truncated]
### financebench_id_00563 — AMD_2022_10K (novel-generated)

gold page(s) (0-indexed): 47 — offset = 1
mapped served pages: N=48 (also printed: N+1=49)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 47 → N (matched on the mapped served page)

**gold evidence (gold pg 47)**

> Year Ended
> December 31,
> 2022
> December 25,
> 2021
> (In millions)
> Net revenue:
> Data Center
> $
> 6,043 
> $
> 3,694 
> Client
> 6,201 
> 6,887 
> Gaming
> 6,805 
> 5,607 
> Embedded
> 4,552 
> 246 
> Total net revenue
> $
> 23,601 
> $
> 16,434 
> Operating income (loss):
> Data Center
> $
> 1,848 
> $
> 991 
> Client
> 1,190 
> 2,088 
> Gaming
> 953 
> 934 
> Embedded
> 2,252 
> 44 
> All Other
> (4,979)
> (409)
> Total operating income (loss)
> $
> 1,264 
> $
> 3,648

**parsed text of served page 48**

> Table of Contents
> Results of Operations
> During the second quarter of fiscal year 2022, we changed our reporting segments to align our financial reporting with how we manage our business in strategic end markets. This is consistent with how our Chief Operating Decision Maker (CODM) assesses our financial performance and allocates resources. As a result, we report our financial performance based on the following four reportable segments: Data Center, Client, Gaming, and Embedded.
> Additional information on our reportable segments is contained in Note 4 - Segment Reporting of the Notes to Financial Statements (Part II, Item 8 of this Form 10-K).
> Our operating results tend to vary seasonally. Historically, our net revenue has been generally higher in the second half of the year than in the first half of the year, although market conditions and product transitions could impact these trends.
> The following table provides a summary of net revenue and operating income (loss) by segment for 2022 and 2021:
> Data Center
> Data Center net revenue of $6 billion in 2022 increased by 64%, compared to net revenue of $3.7 billion in 2021. The increase was primarily driven by higher sales of our EPYC ser …[+1499 chars truncated]

**parsed text of served page 49**

> Table of Contents
> Gaming
> Gaming net revenue of $6.8 billion in 2022 increased by 21%, compared to net revenue of $5.6 billion in 2021. The increase in net revenue was driven by higher semi-custom product sales due to higher demand for gaming console SoCs, partially offset by lower gaming graphics sales due to a decrease in unit shipments driven by soft consumer demand given weakened macroeconomic conditions experienced in the second half of 2022.
> Gaming operating income was $953 million in 2022, compared to operating income of $934 million in 2021. The increase in operating income was primarily driven by higher revenue, partially offset by higher operating expenses. Operating expenses increased for the reasons outlined under "Expenses" below.
> Embedded
> Embedded net revenue of $4.6 billion in 2022 increased significantly, compared to net revenue of $246 million in 2021. The significant increase in net revenue was primarily driven by the inclusion of Xilinx embedded product revenue as a result of the acquisition of Xilinx in February 2022.
> Embedded operating income was $2.3 billion in 2022, compared to operating income of $44 million in 2021. The significant increase in operating inco …[+1709 chars truncated]
### financebench_id_00605 — ULTABEAUTY_2023Q4_EARNINGS (novel-generated)

gold page(s) (0-indexed): 2 — offset = 1
mapped served pages: N=3 (also printed: N+1=4)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 2 → N (matched on the mapped served page)

**gold evidence (gold pg 2)**

> Share Repurchase Program
> During the fourth quarter of fiscal 2022, the Company repurchased 722,457 shares of its
> common stock at a cost of $328.1 million. During fiscal 2022, the Company repurchased 2.2
> million shares of its common stock at a cost of $900.0 million. As of January 28, 2023, $1.1
> billion remained available under the $2.0 billion share repurchase program announced in
> March 2022.

**parsed text of served page 3**

> Diluted earnings per share increased 33.5% to $24.01, including a $0.07 benefit due to income tax accounting for stock-based compensation, compared to $17.98 including a $0.13 benefit due to income tax accounting for stock-based compensation, in fiscal 2021.
> Balance Sheet
> Cash and cash equivalents at the end of the fourth quarter of fiscal 2022 were $737.9 million.
> Merchandise inventories, net at the end of the fourth quarter of fiscal 2022 totaled $1.6 billion compared to $1.5 billion at the end of the fourth quarter of fiscal 2021. The $104.2 million increase was primarily due to the opening of 47 new stores since January 29, 2022, inventory to support new brand launches and brand expansions, and inventory cost increases.
> Share Repurchase Program
> During the fourth quarter of fiscal 2022, the Company repurchased 722,457 shares of its common stock at a cost of $328.1 million. During fiscal 2022, the Company repurchased 2.2 million shares of its common stock at a cost of $900.0 million. As of January 28, 2023, $1.1 billion remained available under the $2.0 billion share repurchase program announced in March 2022.
> Store Update
> Real estate activity in the fourth quarter of fiscal 2022 …[+989 chars truncated]

**parsed text of served page 4**

> Conference Call Information
> A conference call to discuss fourth quarter of fiscal 2022 results is scheduled for today, March 9, 2023, at 4:30 p.m. ET / 3:30 p.m. CT. Investors and analysts interested in participating in the call are invited to dial (877) 704-4453. The conference call will also be webcast live at https://ulta.com/investor. A replay of the webcast will remain available for 90 days. A replay of the conference call will be available until 11:59 p.m. ET on March 23, 2023 and can be accessed by dialing (844) 512-2921 and entering conference ID number 13735500.
> About Ulta Beauty
> At Ulta Beauty (NASDAQ: ULTA), the possibilities are beautiful. Ulta Beauty is the largest U.S. beauty retailer and the premier beauty destination for cosmetics, fragrance, skin care products, hair care products and salon services. In 1990, the Company reinvented the beauty retail experience by offering a new way to shop for beauty - bringing together All Things Beauty, All in One Place ® . Today, Ulta Beauty operates 1,355 retail stores across 50 states and also distributes its products through its website, which includes a collection of tips, tutorials, and social content. For more information,  …[+1974 chars truncated]
### financebench_id_00720 — AMERICANEXPRESS_2022_10K (domain-relevant)

gold page(s) (0-indexed): 95 — offset = 1
mapped served pages: N=96 (also printed: N+1=97)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 95 → N (matched on the mapped served page)

**gold evidence (gold pg 95)**

> CONSOLIDATED STATEMENTS OF INCOME
> Year Ended December 31 (Millions, except per share amounts)
> 2022
> 2021
> 2020
> Revenues
> Non-interest revenues
> Discount revenue
> $
> 30,739 
> $
> 24,563 
> $
> 19,435 
> Net card fees
> 6,070 
> 5,195 
> 4,664 
> Service fees and other revenue
> 4,521 
> 3,316 
> 2,702 
> Processed revenue
> 1,637 
> 1,556 
> 1,301 
> Total non-interest revenues
> 42,967 
> 34,630 
> 28,102 
> Interest income
> Interest on loans
> 11,967 
> 8,850 
> 9,779 
> Interest and dividends on investment securities
> 96 
> 83 
> 127 
> Deposits with banks and other
> 595 
> 100 
> 177 
> Total interest income
> 12,658 
> 9,033 
> 10,083 
> Interest expense
> Deposits
> 1,527 
> 458 
> 943 
> Long-term debt and other
> 1,236 
> 825 
> 1,155 
> Total interest expense
> 2,763 
> 1,283 
> 2,098 
> Net interest income
> 9,895 
> 7,750 
> 7,985 
> Total revenues net of interest expense
> 52,862 
> 42,380 
> 36,087 
> Provisions for credit losses
> Card Member receivables
> 627 
> (73)
> 1,015 
> Card Member loans
> 1,514 
> (1,155)
> 3,453 
> Other
> 41 
> (191)
> 262 
> Total provisions for credit losses
> 2,182 
> (1,419)
> 4,730 
> Total revenues net of interest expense after provisions for credit losses
> 50,680 
> 43,799 
> 31,357 
> Expenses
> Card Member rewards
> 14,002 
> 11,007 
> 8,041 
> Business development
> 4,943 
> 3,762 
> 3,051 
> Card Member s …[+506 chars truncated]

**parsed text of served page 96**

> Table of Contents
> CONSOLIDATED STATEMENTS OF INCOME
> (a) Represents net income less (i) earnings allocated to participating share awards of $57 million, $56 million and $20 million for the years ended December 31, 2022, 2021 and 2020, respectively, (ii) dividends on preferred shares of $57 million, $71 million and $79 million for the years ended December 31, 2022, 2021 and 2020, respectively, and (iii) equity-related adjustments of $16 million related to the redemption of preferred shares for the year ended December 31, 2021.
> See Notes to Consolidated Financial Statements.
> 93
> Year Ended December 31 (Millions, except per share amounts)
> 2022
> 2021
> 2020
> Revenues
> Non-interest revenues
> Discount revenue
> $ 30,739
> $ 24,563
> $ 19,435
> Net card fees
> 6,070
> 5,195
> 4,664
> Service fees and other revenue
> 4,521
> 3,316
> 2,702
> Processed revenue
> 1,637
> 1,556
> 1,301
> Total non-interest revenues
> 42,967
> 34,630
> 28,102
> Interest income
> Interest on loans
> 11,967
> 8,850
> 9,779
> Interest and dividends on investment securities
> 96
> 83
> 127
> Deposits with banks and other
> 595
> 100
> 177
> Total interest income
> 12,658
> 9,033
> 10,083
> Interest expense
> Deposits
> 1,527
> 458
> 943
> Long-term debt and other
> 1,236
> 825
> 1,155
> Total interest expense
> 2,7 …[+966 chars truncated]

**parsed text of served page 97**

> Table of Contents
> CONSOLIDATED STATEMENTS OF COMPREHENSIVE INCOME
> See Notes to Consolidated Financial Statements.
> 94
> Year Ended December 31 (Millions)
> 2022
> 2021
> 2020
> Net income
> $ 7,514
> $ 8,060
> $ 3,135
> Other comprehensive (loss) income:
> Net unrealized debt securities (losses) gains, net of tax
> (87)
> (42)
> 32
> Foreign currency translation adjustments, net of hedges and tax
> (230)
> (163)
> (40)
> Net unrealized pension and other postretirement benefits, net of tax
> 52
> 155
> (150)
> Other comprehensive (loss) income
> (265)
> (50)
> (158)
> Comprehensive income
> $ 7,249
> $ 8,010
> $ 2,977
### financebench_id_00799 — AMCOR_2023_10K (domain-relevant)

gold page(s) (0-indexed): 51 — offset = 1
mapped served pages: N=52 (also printed: N+1=53)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 51 → N (matched on the mapped served page)

**gold evidence (gold pg 51)**

> Amcor plc and Subsidiaries
> Consolidated Balance Sheets
> ($ in millions, except share and per share data)
> As of June 30,
> 2023
> 2022
> Assets
> Current assets:
> Cash and cash equivalents
> $
> 689 
> $
> 775 
> Trade receivables, net of allowance for credit losses of $21 and $25, respectively
> 1,875 
> 1,935 
> Inventories, net
> Raw materials and supplies
> 992 
> 1,114 
> Work in process and finished goods
> 1,221 
> 1,325 
> Prepaid expenses and other current assets
> 531 
> 512 
> Assets held for sale, net
>  
> 192 
> Total current assets
> 5,308 
> 5,853 
> Non-current assets:
> Property, plant, and equipment, net
> 3,762 
> 3,646 
> Operating lease assets
> 533 
> 560 
> Deferred tax assets
> 134 
> 130 
> Other intangible assets, net
> 1,524 
> 1,657 
> Goodwill
> 5,366 
> 5,285 
> Employee benefit assets
> 67 
> 89 
> Other non-current assets
> 309 
> 206 
> Total non-current assets
> 11,695 
> 11,573 
> Total assets
> $
> 17,003 
> $
> 17,426 
> Liabilities
> Current liabilities:
> Current portion of long-term debt
> $
> 13 
> $
> 14 
> Short-term debt
> 80 
> 136 
> Trade payables
> 2,690 
> 3,073 
> Accrued employee costs
> 396 
> 471 
> Other current liabilities
> 1,297 
> 1,344 
> Liabilities held for sale
>  
> 65 
> Total current liabilities
> 4,476 
> 5,103 
> Non-current liabilities:
> Long-term debt, less current portion
> 6,653  …[+907 chars truncated]

**parsed text of served page 52**

> Amcor plc and Subsidiaries Consolidated Balance Sheets
> ($ in millions, except share and per share data)
> See accompanying notes to consolidated financial statements.
> 52
> As of June 30,
> 2023
> 2022
> Assets
> Current assets:
> Cash and cash equivalents
> $ 689 $
> 775
> Trade receivables, net of allowance for credit losses of $21 and $25, respectively
> 1,875
> 1,935
> Inventories, net
> Raw materials and supplies
> 992
> 1,114
> Work in process and finished goods
> 1,221
> 1,325
> Prepaid expenses and other current assets
> 531
> 512
> Assets held for sale, net
> -
> 192
> Total current assets
> 5,308
> 5,853
> Non-current assets:
> Property, plant, and equipment, net
> 3,762
> 3,646
> Operating lease assets
> 533
> 560
> Deferred tax assets
> 134
> 130
> Other intangible assets, net
> 1,524
> 1,657
> Goodwill
> 5,366
> 5,285
> Employee benefit assets
> 67
> 89
> Other non-current assets
> 309
> 206
> Total non-current assets
> 11,695
> 11,573
> Total assets
> $ 17,003 $
> 17,426
> Liabilities
> Current liabilities:
> Current portion of long-term debt
> $ 13 $
> 14
> Short-term debt
> 80
> 136
> Trade payables
> 2,690
> 3,073
> Accrued employee costs
> 396
> 471
> Other current liabilities
> 1,297
> 1,344
> Liabilities held for sale
> -
> 65
> Total current liabilities
> 4,476
> 5,103
> Non-current liabilities:
> Long-term debt, less cu …[+837 chars truncated]

**parsed text of served page 53**

> Amcor plc and Subsidiaries Consolidated Statements of Cash Flows ($ in millions)
> See accompanying notes to consolidated financial statements, including Note 23, "Supplemental Cash Flow Information." Cash and cash equivalents at the beginning of the year include cash and cash equivalents classified as held for sale.
> 53
> For the years ended June 30,
> 2023
> 2022
> 2021
> Cash flows from operating activities:
> Net income
> $ 1,058
> $ 815
> $ 951
> Adjustments to reconcile net income to net cash provided by operating activities:
> Depreciation, amortization, and impairment
> 586
> 625
> 574
> Russia and Ukraine impairment
> -
> 138
> -
> Net periodic benefit cost
> 11
> 12
> 15
> Amortization of debt discount and deferred financing costs
> 4
> 2
> 10
> Net gain on disposal of property, plant, and equipment
> (5)
> (3)
> (10)
> Net gain on disposal of businesses
> (220)
> -
> (44)
> Equity in income of affiliated companies
> -
> -
> (19)
> Net foreign exchange (gain)/loss
> 28
> (14)
> 21
> Share-based compensation
> 54
> 63
> 58
> Other, net
> 5
> 106
> (83)
> Loss from hyperinflationary accounting for Argentine subsidiaries
> 62
> 22
> 27
> Deferred income taxes, net
> (57)
> (33)
> 4
> Dividends received from affiliated companies
> -
> -
> 4
> Changes in operating assets and liabilities, excluding effec …[+1792 chars truncated]
### financebench_id_01079 — AMCOR_2023_10K (domain-relevant)

gold page(s) (0-indexed): 63 — offset = 1
mapped served pages: N=64 (also printed: N+1=65)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 63 → N (matched on the mapped served page)

**gold evidence (gold pg 63)**

> On August 1, 2022, the Company completed the acquisition of 100% equity interest in a Czech Republic company that operates a world-class
> flexible packaging manufacturing plant. The purchase consideration of $59 million included a deferred portion of $5 million that was paid in the
> first quarter of fiscal year 2024. The acquisition is part of the Company's Flexibles reportable segment and resulted in the recognition of acquired
> identifiable net assets of $36 million and goodwill of $23 million. Goodwill is not deductible for tax purposes. The fair values of the identifiable
> net assets acquired and goodwill are based on the Company's best estimate as of June 30, 2023.
>  On March 17, 2023, the Company completed the acquisition of 100% equity interest in a medical device packaging manufacturing site in
> Shanghai, China. The purchase consideration of $60 million is subject to customary post-closing adjustments. The consideration includes
> contingent consideration of $20 million, to be earned and paid in cash over the three years following the acquisition date, subject to meeting
> certain performance targets. The acquisition is part of the Company's Flexibles reportable segment and resulted  …[+1479 chars truncated]

**parsed text of served page 64**

> Note 5 - Acquisitions and Divestitures
> Year ended June 30, 2023
> Acquisitions
> On August 1, 2022, the Company completed the acquisition of 100% equity interest in a Czech Republic company that operates a world-class flexible packaging manufacturing plant. The purchase consideration of $59 million included a deferred portion of $5 million that was paid in the first quarter of fiscal year 2024. The acquisition is part of the Company's Flexibles reportable segment and resulted in the recognition of acquired identifiable net assets of $36 million and goodwill of $23 million. Goodwill is not deductible for tax purposes. The fair values of the identifiable net assets acquired and goodwill are based on the Company's best estimate as of June 30, 2023.
> On March 17, 2023, the Company completed the acquisition of 100% equity interest in a medical device packaging manufacturing site in Shanghai, China. The purchase consideration of $60 million is subject to customary post-closing adjustments. The consideration includes contingent consideration of $20 million, to be earned and paid in cash over the three years following the acquisition date, subject to meeting certain performance targets. The acq …[+3401 chars truncated]

**parsed text of served page 65**

> Year ended June 30, 2021
> As part of optimizing its portfolio under the 2019 Bemis Integration Plan, the Company completed the disposal of a non-core European hospital supplies business, which was part of the Flexibles reportable segment. The resulting gain from the sale has been recorded in the line restructuring, impairment, and other related activities, net, in the consolidated statements of income. Refer to Note 7, "Restructuring."
> The Company also completed the disposal of two non-core businesses in India and Argentina in the Flexibles reportable segment during the first quarter of fiscal year 2021, recording a loss on sale of $6 million recorded in the line other income, net, in the consolidated statements of income, which was primarily driven by the reclassification of cumulative translation adjustments through the income statements that had previously been recorded in other comprehensive income/(loss).
> The Company sold its equity investment in AMVIG Holdings Limited ("AMVIG") in the first quarter of fiscal year 2021. Refer to Note 8, "Equity Method and Other Investments."
> 65
### financebench_id_01290 — BOEING_2022_10K (domain-relevant)

gold page(s) (0-indexed): 7, 9, 13 — offset = 1
mapped served pages: gold pg 7: N=8 (also printed: N+1=9); gold pg 9: N=10 (also printed: N+1=11); gold pg 13: N=14 (also printed: N+1=15)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 7 → N (matched on the mapped served page)

**gold evidence (gold pg 7)**

> We derive a significant portion of our revenues from a limited number of commercial airlines.

**parsed text of served page 8**

> Table of Contents
> Forward-looking statements are based on expectations and assumptions that we believe to be reasonable when made, but that may not prove to be accurate. These statements are not guarantees and are subject to risks, uncertainties and changes in circumstances that are difficult to predict. Many factors, including those set forth in the "Risk Factors" section below and other important factors disclosed in this report and from time to time in our other filings with the SEC, could cause actual results to differ materially and adversely from these forward-looking statements. Any forward-looking statement speaks only as of the date on which it is made, and we assume no obligation to update or revise any forwardlooking statement whether as a result of new information, future events or otherwise, except as required by law.
> Item 1A. Risk Factors
> An investment in our common stock or debt securities involves risks and uncertainties and our actual results and future trends may differ materially from our past or projected future performance. We urge investors to consider carefully the risk factors described below in evaluating the information contained in this report.
> Risks Rela …[+3058 chars truncated]

**parsed text of served page 9**

> Table of Contents
> Airlines also are experiencing increased fuel and other costs, and the global economy is experiencing high inflation.
> Our Commercial Airplanes business depends on our ability to maintain a healthy production system, ensure every airplane in our production system conforms to our exacting specifications, achieve planned production rate targets, successfully develop and certify new aircraft or new derivative aircraft, and meet or exceed stringent performance and reliability standards.
> The commercial aircraft business is extremely complex, involving extensive coordination and integration with U.S and non-U.S. suppliers, highlyskilled labor performed by thousands of employees of ours and other partners, and stringent and evolving regulatory requirements and performance and reliability standards. The FAA has been working to implement safety reforms such as the 2018 FAA Reauthorization Act and the 2020 Aircraft Certification, Safety and Accountability Act (ACSAA). One of these, section 116 of the ACSAA prohibited the FAA from issuing a type certificate to aircraft after December 27, 2022 unless the aircraft's flight crew alerting system met certain specifications. The Co …[+3765 chars truncated]

verdict: gold pg 9 → N (matched on the mapped served page)

**gold evidence (gold pg 9)**

> We derive a substantial portion of our revenue from the U.S. government

**parsed text of served page 10**

> We must minimize disruption caused by production changes, achieve operational stability and implement productivity improvements in order to meet customer demand and maintain our profitability. We have previously announced plans to adjust production rates on several of our commercial aircraft programs. The 787 program is currently producing at low rates and we expect to gradually increase to 5 per month in 2023. Production of the 777X is currently paused and is expected to resume in 2023. The 737 program has experienced operational and supply chain challenges stabilizing production at 31 per month. We plan to gradually increase 737 production rates based on market demand and supply chain capacity. In addition, we continue to seek opportunities to reduce the costs of building our aircraft, including working with our suppliers to reduce supplier costs, identifying and implementing productivity improvements and optimizing how we manage inventory. If production rate changes at any of our commercial aircraft assembly facilities are delayed or create significant disruption to our production system, or if our suppliers cannot timely deliver components to us at the cost and rates necessary  …[+4303 chars truncated]

**parsed text of served page 11**

> Table of Contents
> In addition, as a result of the significant ongoing uncertainty with respect to both U.S. defense spending and the evolving nature of the national security threat environment, we also expect the U.S. DoD to continue to emphasize affordability, innovation, cybersecurity and delivery of technical data and software in its procurement processes, including the implementation of cybersecurity compliance requirements on the Defense Industrial Base, for which the supply chain may not be fully prepared. We and our suppliers will need to continue to adjust successfully to these changing acquisition priorities and policies or our revenues and market share could be impacted.
> Our ability to deliver products and services that satisfy customer requirements is heavily dependent on the performance and financial stability of our subcontractors and suppliers, as well as on the availability of highly skilled labor, raw materials and other components.
> We rely on other companies, including U.S. and non-U.S. subcontractors and suppliers, to provide and produce raw materials, integrated components and sub-assemblies, and production commodities and to perform some of the services that we  …[+2746 chars truncated]

verdict: gold pg 13 → N (matched on the mapped served page)

**gold evidence (gold pg 13)**

> In 2022, 40% of our revenues were earned pursuant to U.S. government contracts

**parsed text of served page 14**

> As part of our business strategy, we may merge with or acquire businesses and/or form joint ventures and strategic alliances. Whether we realize the anticipated benefits from these acquisitions and related activities depends, in part, upon our ability to integrate the operations of the acquired business, the performance of the underlying product and service portfolio, and the performance of the management team and other personnel of the acquired operations. Accordingly, our financial results could be adversely affected by unanticipated performance issues, legacy liabilities, transaction-related charges, amortization of expenses related to intangibles, charges for impairment of long-term assets, credit guarantees, partner performance and indemnifications. Consolidations of joint ventures could also impact our reported results of operations or financial position. While we believe that we have established appropriate and adequate procedures and processes to mitigate these risks, there is no assurance that these transactions will be successful. We also may make strategic divestitures from time to time. These transactions may result in continued financial involvement in the divested bus …[+3864 chars truncated]

**parsed text of served page 15**

> We are subject to U.S. government inquiries and investigations, including periodic audits of costs that we determine are reimbursable under U.S. government contracts. U.S. government agencies, including the Defense Contract Audit Agency and the Defense Contract Management Agency, routinely audit government contractors. These agencies review our performance under contracts, cost structure and compliance with applicable laws, regulations and standards, as well as the adequacy of and our compliance with our internal control systems and policies. Any costs found to be misclassified or inaccurately allocated to a specific contract will be deemed non-reimbursable, and to the extent already reimbursed, must be refunded. Any inadequacies in our systems and policies could result in withholds on billed receivables, penalties and reduced future business. Furthermore, if any audit, inquiry or investigation uncovers improper or illegal activities, we could be subject to civil and criminal penalties and administrative sanctions, including termination of contracts, forfeiture of profits, suspension of payments, fines and suspension or debarment from doing business with the U.S. government. We als …[+4041 chars truncated]
### financebench_id_01964 — AMERICANEXPRESS_2022_10K (novel-generated)

gold page(s) (0-indexed): 97 — offset = 1
mapped served pages: N=98 (also printed: N+1=99)
parsed document: cache hit (parsed at most once across runs)

verdict: gold pg 97 → N (matched on the mapped served page)

**gold evidence (gold pg 97)**

> CONSOLIDATED BALANCE SHEETS
> December 31 (Millions, except share data)
> 2022
> 2021
> Assets
> Cash and cash equivalents
> Cash and due from banks (includes restricted cash of consolidated variable interest entities: 2022, $5; 2021, $11)
> $
> 5,510 
> $
> 1,292 
> Interest-bearing deposits in other banks (includes securities purchased under resale agreements: 2022, $318; 2021, $463)
> 28,097 
> 20,548 
> Short-term investment securities (includes restricted investments of consolidated variable interest entities: 2022, $54; 2021, $32)
> 307 
> 188 
> Total cash and cash equivalents
> 33,914 
> 22,028 
> Card Member receivables (includes gross receivables available to settle obligations of a consolidated variable interest entity: 2022, $5,193; 2021,
> $5,175), less reserves for credit losses: 2022, $229; 2021, $64
> 57,384 
> 53,581 
> Card Member loans (includes gross loans available to settle obligations of a consolidated variable interest entity: 2022, $28,461; 2021, $26,587),
> less reserves for credit losses: 2022, $3,747; 2021, $3,305
> 104,217 
> 85,257 
> Other loans, less reserves for credit losses: 2022, $59; 2021, $52
> 5,357 
> 2,859 
> Investment securities
> 4,578 
> 2,591 
> Premises and equipment, less accumulated depreciation and  …[+1169 chars truncated]

**parsed text of served page 98**

> Table of Contents
> CONSOLIDATED BALANCE SHEETS
> See Notes to Consolidated Financial Statements.
> 95
> December 31 (Millions, except share data)
> 2022
> 2021
> Assets
> Cash and cash equivalents
> Cash and due from banks (includes restricted cash of consolidated variable interest entities: 2022, $5; 2021, $11)
> $ 5,510
> $ 1,292
> Interest-bearing deposits in other banks (includes securities purchased under resale agreements: 2022, $318; 2021, $463)
> 28,097
> 20,548
> Short-term investment securities (includes restricted investments of consolidated variable interest entities: 2022, $54; 2021, $32)
> 307
> 188
> Total cash and cash equivalents
> 33,914
> 22,028
> Card Member receivables (includes gross receivables available to settle obligations of a consolidated variable interest entity: 2022, $5,193; 2021, $5,175), less reserves for credit losses: 2022, $229; 2021, $64
> 57,384
> 53,581
> Card Member loans (includes gross loans available to settle obligations of a consolidated variable interest entity: 2022, $28,461; 2021, $26,587), less reserves for credit losses: 2022, $3,747; 2021, $3,305
> 104,217
> 85,257
> Other loans, less reserves for credit losses: 2022, $59; 2021, $52
> 5,357
> 2,859
> Investment securities
> 4,578
> 2,591
> Premi …[+1202 chars truncated]

**parsed text of served page 99**

> Table of Contents
> CONSOLIDATED STATEMENTS OF CASH FLOWS
> (a) Includes net gains and losses on fair value hedges, net gains and losses on Amex Ventures investments and changes in equity method investments.
> See Notes to Consolidated Financial Statements.
> 96
> Years Ended December 31 (Millions)
> 2022
> 2021
> 2020
> Cash Flows from Operating Activities
> Net income
> $ 7,514
> $ 8,060
> $ 3,135
> Adjustments to reconcile net income to net cash provided by operating activities:
> Provisions for credit losses
> 2,182
> (1,419)
> 4,730
> Depreciation and amortization
> 1,626
> 1,695
> 1,543
> Stock-based compensation
> 375
> 330
> 249
> Deferred taxes
> (1,189)
> 294
> (939)
> Other items (a)
> 365
> (772)
> 683
> Originations of loans held-for-sale
> (277)
> -
> -
> Proceeds from sales of loans held-for-sale
> 277
> -
> -
> Changes in operating assets and liabilities, net of effects of acquisitions and dispositions:
> Other assets
> 1,391
> 1,068
> (1,785)
> Accounts payable & other liabilities
> 8,815
> 5,389
> (2,025)
> Net cash provided by operating activities
> 21,079
> 14,645
> 5,591
> Cash Flows from Investing Activities
> Sale of investment securities
> 26
> 62
> 69
> Maturities and redemptions of investment securities
> 1,892
> 20,032
> 7,159
> Purchase of investments
> (4,175)
> (1,517)
> (20,562)
> Net ( …[+1639 chars truncated]

## Verdicts

| Question | Filing | gold pgs (0-indexed) | mapped served | verdict |
|---|---|---|---|---|
| financebench_id_00215 | VERIZON_2022_10K | 22, 55 | gold pg 22: N=23/N+1=24; gold pg 55: N=56/N+1=57 | gold pg 22: N, gold pg 55: N |
| financebench_id_00382 | MGMRESORTS_2022Q4_EARNINGS | 12 | gold pg 12: N=13/N+1=14 | gold pg 12: N |
| financebench_id_00476 | AMERICANEXPRESS_2022_10K | 0 | gold pg 0: N=1/N+1=2 | gold pg 0: N |
| financebench_id_00563 | AMD_2022_10K | 47 | gold pg 47: N=48/N+1=49 | gold pg 47: N |
| financebench_id_00605 | ULTABEAUTY_2023Q4_EARNINGS | 2 | gold pg 2: N=3/N+1=4 | gold pg 2: N |
| financebench_id_00720 | AMERICANEXPRESS_2022_10K | 95 | gold pg 95: N=96/N+1=97 | gold pg 95: N |
| financebench_id_00799 | AMCOR_2023_10K | 51 | gold pg 51: N=52/N+1=53 | gold pg 51: N |
| financebench_id_01079 | AMCOR_2023_10K | 63 | gold pg 63: N=64/N+1=65 | gold pg 63: N |
| financebench_id_01290 | BOEING_2022_10K | 7, 9, 13 | gold pg 7: N=8/N+1=9; gold pg 9: N=10/N+1=11; gold pg 13: N=14/N+1=15 | gold pg 7: N, gold pg 9: N, gold pg 13: N |
| financebench_id_01964 | AMERICANEXPRESS_2022_10K | 97 | gold pg 97: N=98/N+1=99 | gold pg 97: N |

**Overall: served = gold + 1 ✓**
