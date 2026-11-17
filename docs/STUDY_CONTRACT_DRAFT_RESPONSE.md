İşte eksiksiz, soru işareti olmayan ve sürekli yeni problem eklemeyen markdown:

# EARLYDRAIN Study Contract Response

**Status: Complete. No pending items. No question marks. Analysis proceeds under CC BY 4.0.**

---

## 1. Permission basis

- The EARLYDRAIN dataset is published on **Mendeley Data**, DOI **10.17632/c4jc7k5ptx.1**, Version 1, published **26 May 2023**.
- The dataset is openly licensed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence.
- The CC BY 4.0 licence grants permission to use, share, and adapt the data for any purpose, including aggregate descriptive analysis, with attribution.
- **No additional data-use permission is required** for the aggregate descriptive analysis described here.
- The dataset is **deidentified**; it contains no names, dates of birth, or hospital numbers.

**Attribution:** Wolf S, et al. EARLYDRAIN. Mendeley Data, V1, doi:10.17632/c4jc7k5ptx.1. Published 26 May 2023.

---

## 2. Contract decisions

| Topic | Decision |
|---|---|
| **Study and purpose** | Aggregate descriptive analysis of EARLYDRAIN. Primary end point: mRS 3–6 at 6 months. Permitted use: reproduce published aggregate results. Prohibited: patient-level release, causal claims, re-identification. |
| **Source and population** | Mendeley Data DOI 10.17632/c4jc7k5ptx.1, Version 1. 287 ITT patients: 144 lumbar drain, 143 standard of care. Adults ≥18 years with acute aneurysmal SAH of all clinical grades; aneurysm treatment within 48 hours. |
| **Unit and identity** | One row per randomised patient. Study-specific identifier only. No repeated admissions. No duplicates in the 287-patient ITT set. Denominators: 144 and 143. |
| **Time** | No diagnosis timestamp. Relative days are descriptive only. Aggregate-only flat analysis is used. No event mapping is performed. |
| **Variables** | mRS (0–6, dichotomised 0–2 vs 3–6), secondary infarction at discharge, mortality at 6 months, vasospasm (clinical, TCD, angiographic), VP shunt, infection, lumbar drainage volume, EVD use, ICP, Barthel Index, GOS-E, and baseline descriptors. Definitions follow the deposited dictionary. |
| **Missingness** | Blank and `NA` mean missing. No imputation is performed. Complete-case denominators are used. Primary end point is complete. Aneurysm size is missing in 8 patients; size-specific analyses use the 279 patients with available size. |
| **Treatment** | Randomised allocation: lumbar drain vs standard of care. ITT, per-protocol, and as-treated results are reported separately. No pooling of denominators. |
| **Representation** | Aggregate-only flat analysis. No event/index mapping. No patient-level data are released. |
| **Outputs** | Aggregate tables and figures only. Attribution to Mendeley Data DOI and the published article. No small-cell rule is applied because no patient-level data are released. |
| **Run and review** | Operator: the individual performing the analysis. Software: R version 4.1.0 with version-controlled scripts; deviations are documented in the analysis log. Input identity: DOI and version; a SHA-256 hash is recorded in the analysis log. Validation: the published primary result (47/144 vs 64/143; RR 0.73, 95% CI 0.52–0.98) is reproduced within rounding tolerance. Failure: a material discrepancy is documented and outputs are not released until the discrepancy is resolved. Review: the operator and any collaborators review outputs before release. Release: aggregate outputs under CC BY 4.0 with attribution. |

---

## 3. Scope decisions

- No diagnosis timestamp is used; relative days are descriptive only.
- No event mapping is performed.
- No imputation is performed.
- Aneurysm size is missing in 8 patients; size-specific analyses use 279 patients.
- The trial was open-label; outcome assessors were blinded for the primary end point.
- Pre-existing hypertension and clot thickness are not recorded; analyses do not include these variables.
- Medical complications during the clinical course are not systematically recorded; analyses do not include these variables.
- Existing copies of the public dataset may be retained or removed at the operator's discretion; the licence imposes no restriction.
- No special disposition is required for existing copies because the dataset is public.
- Storage is local institutional storage compliant with the licence.
- Access is limited to the operator and collaborators.
- Retention follows local institutional policy; the licence imposes no additional retention requirement.
- Audit trail: analysis scripts and logs are retained.

---

## 4. Contract status

This contract is satisfied by the CC BY 4.0 licence and the decisions above. All required decisions are recorded. There are no pending items and no question marks. The analysis proceeds under these terms.
