# MedGemma 2 · MedCalc-Bench v1.2 direct evaluation

Google sampling with thinking enabled, 16,384 completion tokens, temperature 1.0, top-p 0.95, top-k 64 and seed 553. Rows are ordered by SHA-256 of `medcalc-full-553/ROW`. The 100-case checkpoint is included once in the full run. Earlier pilots and the interrupted greedy run are excluded. Intervals use 5,000 bootstrap draws over exact note text and describe case mix only. Strict extraction requires a JSON string answer. The alternative removes only outer Markdown fences. Numerical scoring is identical. Latency includes queueing and cold start.

## Coverage · 1100/1100

- Correct once unwrapped 747/1100, 67.9% (65.2 to 70.6)
- Strictly correct 200/1100, 18.2% (15.9 to 20.5)
- Accepted answers 1047/1100 after fence removal, 276/1100 strict
- Fenced responses 780, empty responses 3, truncated responses 3
- Median reasoning tokens 2,572, mean completion tokens 3,190
- Total input tokens 811,825, completion tokens 3,508,502
- Median request time 57.5 s, 95th percentile 191.4 s
- Calculators represented 55

## First 100 cases

- Correct once unwrapped 70/100, 70.0% (61.0 to 79.0)
- Strictly correct 22/100, 22.0% (14.0 to 30.0)
- Accepted answers 98/100 after fence removal, 28/100 strict
- Fenced responses 70, empty responses 0, truncated responses 0
- Median reasoning tokens 2,539, mean completion tokens 3,181
- Total input tokens 73,159, completion tokens 318,089
- Median request time 67.8 s, 95th percentile 234.9 s
- Calculators represented 46

## Errors by calculator

| Calculator | After fence removal | Strict | Truncated |
|---|---:|---:|---:|
| APACHE II Score | 19/20 | 20/20 | 0 |
| Adjusted Body Weight | 1/20 | 20/20 | 0 |
| Albumin Corrected Anion Gap | 3/20 | 18/20 | 0 |
| Albumin Corrected Delta Gap | 8/20 | 20/20 | 0 |
| Albumin Corrected Delta Ratio | 15/20 | 20/20 | 0 |
| Anion Gap | 0/20 | 13/20 | 0 |
| Body Mass Index (BMI) | 1/20 | 20/20 | 1 |
| Body Surface Area Calculator | 1/20 | 19/20 | 0 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 8/20 | 13/20 | 0 |
| CKD-EPI Equations for Glomerular Filtration Rate | 2/20 | 20/20 | 0 |
| CURB-65 Score for Pneumonia Severity | 0/20 | 11/20 | 0 |
| Calcium Correction for Hypoalbuminemia | 1/20 | 15/20 | 0 |
| Caprini Score for Venous Thromboembolism (2005) | 18/20 | 20/20 | 0 |
| Centor Score (Modified/McIsaac) for Strep Pharyngitis | 9/20 | 17/20 | 0 |
| Charlson Comorbidity Index (CCI) | 15/20 | 18/20 | 0 |
| Child-Pugh Score for Cirrhosis Mortality | 6/20 | 16/20 | 0 |
| Creatinine Clearance (Cockcroft-Gault Equation) | 3/20 | 20/20 | 0 |
| Delta Gap | 2/20 | 16/20 | 0 |
| Delta Ratio | 9/20 | 20/20 | 0 |
| Estimated Due Date | 5/20 | 9/20 | 0 |
| Estimated Gestational Age | 0/20 | 19/20 | 0 |
| Estimated of Conception | 0/20 | 0/20 | 0 |
| FeverPAIN Score for Strep Pharyngitis | 15/20 | 16/20 | 0 |
| Fibrosis-4 (FIB-4) Index for Liver Fibrosis | 4/20 | 20/20 | 0 |
| Fractional Excretion of Sodium (FENa) | 1/20 | 17/20 | 1 |
| Framingham Risk Score for Hard Coronary Heart Disease | 20/20 | 20/20 | 0 |
| Free Water Deficit | 5/20 | 20/20 | 0 |
| Glasgow Coma Score (GCS) | 3/20 | 8/20 | 0 |
| Glasgow-Blatchford Bleeding Score (GBS) | 18/20 | 19/20 | 0 |
| HAS-BLED Score for Major Bleeding Risk | 8/20 | 14/20 | 0 |
| HEART Score for Major Cardiac Events | 17/20 | 18/20 | 0 |
| HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | 1/20 | 19/20 | 1 |
| Ideal Body Weight | 0/20 | 17/20 | 0 |
| LDL Calculated | 0/20 | 19/20 | 0 |
| MDRD GFR Equation | 2/20 | 19/20 | 0 |
| MELD Na (UNOS/OPTN) | 17/20 | 19/20 | 0 |
| Maintenance Fluids Calculations | 0/20 | 12/20 | 0 |
| Mean Arterial Pressure (MAP) | 1/20 | 16/20 | 0 |
| Morphine Milligram Equivalents (MME) Calculator | 16/20 | 16/20 | 0 |
| PERC Rule for Pulmonary Embolism | 20/20 | 20/20 | 0 |
| PSI Score: Pneumonia Severity Index for CAP | 14/20 | 18/20 | 0 |
| QTc Bazett Calculator | 0/20 | 8/20 | 0 |
| QTc Framingham Calculator | 0/20 | 17/20 | 0 |
| QTc Fridericia Calculator | 0/20 | 13/20 | 0 |
| QTc Hodges Calculator | 13/20 | 20/20 | 0 |
| QTc Rautaharju Calculator | 9/20 | 19/20 | 0 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 2/20 | 18/20 | 0 |
| SIRS Criteria | 2/20 | 11/20 | 0 |
| Sequential Organ Failure Assessment (SOFA) Score | 10/20 | 15/20 | 0 |
| Serum Osmolality | 1/20 | 20/20 | 0 |
| Sodium Correction for Hyperglycemia | 2/20 | 19/20 | 0 |
| Steroid Conversion Calculator | 17/20 | 18/20 | 0 |
| Target weight | 0/20 | 7/20 | 0 |
| Wells' Criteria for DVT | 5/20 | 12/20 | 0 |
| Wells' Criteria for Pulmonary Embolism | 4/20 | 12/20 | 0 |
