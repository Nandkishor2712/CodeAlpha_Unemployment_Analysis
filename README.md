# CodeAlpha — Task 2: Unemployment Analysis with Python

Data cleaning, exploratory data analysis, Covid-19 shock quantification, seasonal trend investigation, and policy analysis on monthly Indian unemployment data (`Unemployment in India.csv`, May 2019 – June 2020).

---

## 1. Data Cleaning & Preparation
Inspecting `Unemployment in India.csv` revealed several data quality issues handled in `unemployment_analysis.py`:
- **Blank Rows:** Removed **28 all-empty separator/trailing rows** (`768` raw rows → `740` clean records).
- **Whitespace Artifacts:** Stripped leading spaces from column headers (`' Date'`, `' Frequency'`, `' Estimated Unemployment Rate (%)'`, etc.) and string fields (`' Monthly'`, `' 31-05-2019'`).
- **Date Parsing & Feature Engineering:** Parsed `Date` (`%d-%m-%Y`) spanning **2019-05-31 to 2020-06-30** across **28 states/UTs** (`381` Urban records, `359` Rural records), and tagged `Pre-Covid (May 2019-Feb 2020)` vs `Covid-19 (Mar-Jun 2020)` phases (`Lockdown Onset`, `Lockdown Peak Apr-May 2020`, `Early Reopening Jun 2020`).
- **Duplicates & Missing Values After Cleaning:** 0 duplicate rows and 0 missing values remain across all 740 records.

---

## 2. Key Findings

### A. National Covid-19 Lockdown Shock
- **Pre-Covid Baseline (May 2019 – Feb 2020):** Monthly average unemployment hovered stably between **8.87%** and **9.96%** (overall Pre-Covid mean: **9.51%**), with a mean Labour Participation Rate (LPR) of **43.89%**.
- **Lockdown Onset (Mar 2020):** Unemployment rose to **10.70%** as restrictions began in late March.
- **Lockdown Peak (Apr–May 2020):** Mean unemployment surged to **23.64%** in April 2020 and **24.88%** in May 2020 (combined Apr–May mean: **24.26%**), while mean LPR fell sharply to **36.82%** (dropping to **35.14%** in April 2020). Total reported employment across tracked regions fell from **403.0M** in Feb 2020 to **269.4M** in Apr 2020.
- **Statistical Significance:**
  - Unemployment Rate (Covid vs Pre-Covid): Welch's $t = 7.5168$, $p = 1.10 \times 10^{-12}$ (Mann-Whitney $U = 74367.0$, $p = 1.74 \times 10^{-14}$).
  - Labour Participation Rate (Lockdown Peak vs Pre-Covid): Welch's $t = -8.1977$, $p = 1.56 \times 10^{-13}$.
- **Early Reopening (Jun 2020):** Mean unemployment declined to **11.90%** and LPR recovered partially to **40.55%**, remaining below pre-pandemic participation.

### B. Rural vs. Urban Divide

| Area | Period | Mean Unemployment (%) | Median Unemployment (%) | Max (%) | Mean LPR (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Rural** | Pre-Covid (May 2019–Feb 2020) | 8.09 | 5.79 | 31.91 | 45.56 |
| **Rural** | Covid-19 (Mar–Jun 2020) | 16.18 | 12.50 | 74.51 | 41.58 |
| **Urban** | Pre-Covid (May 2019–Feb 2020) | 10.84 | 7.88 | 34.69 | 42.31 |
| **Urban** | Covid-19 (Mar–Jun 2020) | 19.28 | 15.22 | 76.74 | 37.21 |

- **Urban vulnerability:** Urban India consistently experienced higher baseline unemployment (+2.75 pp over rural pre-Covid) and suffered a steeper lockdown shock, with urban LPR falling to **37.21%** during Mar–Jun 2020 due to closures in services, retail, construction, and informal urban enterprises.

### C. Hardest-Hit States & Structural vs. Shock Regions
- **Biggest Lockdown Surges (Apr–May 2020 vs Pre-Covid):**
  1. **Puducherry:** 1.59% → 75.42% (**+73.82 pp**), rebounding rapidly to 4.55% in June 2020
  2. **Jharkhand:** 14.28% → 57.12% (**+42.84 pp**), remaining elevated at 20.45% in June 2020
  3. **Tamil Nadu:** 2.84% → 40.85% (**+38.02 pp**), accompanied by a **-16.20 pp** drop in LPR
  4. **Bihar:** 13.83% → 47.25% (**+33.41 pp**), remaining at 16.47% in June 2020
  5. **Karnataka:** 3.23% → 24.47% (**+21.24 pp**)
- **Chronic High-Unemployment Regions (Pre-Covid):** **Tripura** (29.01%), **Haryana** (22.94%, rising to 40.30% at peak and 32.49% in June 2020), **Himachal Pradesh** (19.13%), **Jammu & Kashmir** (17.22%), and **Chandigarh** (16.32%).
- **Hidden Distress via LPR Collapse:** Several states saw sharp drops in LPR during lockdown peak — **Tamil Nadu** (-16.20 pp), **Tripura** (-15.52 pp), **Himachal Pradesh** (-14.67 pp), **Chhattisgarh** (-12.63 pp), **Kerala** (-12.60 pp), and **Delhi** (-12.29 pp). When workers exit the labor force entirely due to mobility curbs, headline unemployment rates alone understate true joblessness.

### D. Seasonal & Year-over-Year Patterns
- **Pre-Covid Seasonal Rhythm:** Rural unemployment dipped during peak agricultural activity (**7.07%** in May 2019, **7.04%** in Sep 2019) and edged higher in October (**9.05%**), whereas Urban unemployment stayed steady between **10.23%** (Jul 2019) and **11.98%** (Jan 2020).
- **Year-over-Year (May & June 2019 vs 2020):**
  - **May:** **8.87%** (2019) vs **24.88%** (2020) — a **+16.01 pp** YoY shock with ~100.3M fewer reported employed persons in the tracked sample.
  - **June:** **9.30%** (2019) vs **11.90%** (2020), while mean LPR remained **3.20 pp lower** (40.55% vs 43.75%).

---

## 3. Policy Insights & Recommendations
1. **Expand Urban Employment Guarantees & MSME Liquidity:** Because urban areas experienced both higher baseline unemployment (10.84%) and a sharper Covid spike (19.28% Mar–Jun mean), social safety nets cannot rely solely on rural schemes (like MGNREGA); urban public-works programs and wage/credit support for MSMEs and informal service workers are essential.
2. **Track LPR Alongside Headline Unemployment:** Policymakers should trigger relief packages using composite labor stress indicators (Unemployment Rate + LPR drop) so states experiencing "discouraged worker" exits (e.g., Tamil Nadu, Kerala, Himachal Pradesh, Tripura) are not overlooked.
3. **Target Chronic & Return-Migrant Corridors:** States combining high structural unemployment with severe lockdown shocks (**Bihar, Jharkhand, Haryana, Tripura**) require targeted skill-matching, local non-farm job creation, and portable social protection for interstate migrant workers.
4. **Build Counter-Cyclical Seasonal Buffers:** Rural off-season bumps (e.g., post-monsoon October transitions) can be smoothed through pre-scheduled rural infrastructure and agro-processing works.

---

## 4. Generated Outputs (`outputs/`)
- `01_national_unemployment_and_lpr_trend.png` — National monthly Unemployment Rate & LPR dual-axis trend
- `02_rural_vs_urban_covid_impact.png` — Rural vs Urban trajectory and Pre-Covid vs Covid-19 distributions
- `03_statewise_covid_shock.png` — Top 15 regions ranked by percentage-point surge during lockdown peak
- `04_state_month_heatmap.png` — Full 28-region × 14-month unemployment heatmap
- `05_seasonal_yoy_and_lpr_relationship.png` — Year-over-Year (May/June) comparison & Unemployment vs LPR scatter
- `cleaned_unemployment_india.csv`, `monthly_summary.csv`, `area_period_summary.csv`, `state_covid_impact.csv`, `analysis_summary.json`

---

## 5. How to Run
```bash
python unemployment_analysis.py
```
