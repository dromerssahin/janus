# Neurosurgical source leads

These source-specific leads may inform technical comparisons or a later reserved
reference under [decision 0043](decisions/0043-clinician-guided-realism.md).
They do not replace the [intake gates](INDEPENDENT_EVALUATION_INTAKE.md) for a
reserved evaluation, authorize a source search, or establish suitability.

Initial metadata-only search on 2026-11-12; a new metadata-only search was
performed on 2026-11-12 after the user explicitly requested that the source
search resume. These are leads, not approved
references. The cranial/spine workbook was subsequently downloaded. Its header
inspection inadvertently displayed one full data row including an outcome;
workbook outcomes were not otherwise analyzed and are not wholly uninspected.
Its age, sex, ASA, cranial/spine and urgency fields were later inspected for an
exploratory encounter-level comparison; see
`datasets/results/technical-cohort-comparison-20261112/`.

- [Surgically treated intracerebral hemorrhage cohort](https://data.mendeley.com/datasets/d53fwzfskk/1),
  DOI 10.17632/d53fwzfskk.1, CC BY 4.0: 148 patients, admission information
  and six-month mRS are described. Publisher metadata lists a workbook and its
  SHA-256 `ec9d5348672a967773072c88c7c208f4e662ac454757779776ba0c6fad078288`.
  Same hospital as the inspected Suwa reference; patient overlap is unknown.
  Frozen discharge-task compatibility is not established. A separately frozen
  within-cohort study may be possible after schema and timing review, but would
  not independently validate an EARLYDRAIN-trained model.
- [Cranial and spine surgery complications](https://data.mendeley.com/datasets/dtvwhhczf3/1),
  DOI 10.17632/dtvwhhczf3.1, CC BY 4.0: acquired under ignored
  `datasets/cranial-spine-complications/` with source hash and retrieval date
  recorded there. Headers identify encounters but do not establish a patient
  key, complication definitions or observation window. Suitability remains
  pending; the same-author publication's linkage to the workbook is unverified.
- [Neurosurgical meningioma radiomics](https://zenodo.org/records/21911257),
  DOI 10.5281/zenodo.21911257, data described as CC BY 4.0: 236 subjects,
  radiomics and tumor grade; the landing page does not establish compatibility
  with the frozen tasks. A new study requires a separate prespecified protocol.
- [JinhuaNSICU](https://ngdc.cncb.ac.cn/omix/release/OMIX011033), accession
  OMIX011033, is listed as controlled-access, despite a publication describing
  open accessibility. It does not meet the current request for open data. The
  [published schema](https://doi.org/10.1038/s41597-025-05915-8) was reviewed
  without patient outcomes on 2026-11-12; the repository does not offer a
  separate public dictionary file. Status below means *documented in the
  public schema*, not an assertion about every value in the controlled data:

  | Item | Status | Evidence or limitation |
  | --- | --- | --- |
  | Patient and admission identifiers | Present | `subject_id` and `hadm_id` identify patients and hospitalizations. |
  | mRS | Not established | No dedicated mRS field or validated extraction and follow-up time established. |
  | Admission sedation | Not established | Timed medication and anesthesia records exist; they do not establish the frozen sedation variable. |
  | Initial CT IVH | Not established | Examination reports exist; no validated initial-CT IVH coding or extraction rule established. |
  | Secondary infarction | Not established | Diagnoses and imaging reports exist; no validated new infarct definition or discharge ascertainment established. |
  | Admission-relative timing | Partial | The schema reports minute-based timestamps for several records; their reference point and availability for each proposed mapping need verification. |

  Decision: no-go for the frozen task because equivalence and open access are
  not established. “Not established” is not evidence that a field is absent.
  The original frozen discharge tasks also include infection; no equivalent
  discharge infection endpoint has been established. No controlled data were
  downloaded. Path B is recorded in decision 0040.
- [INSPIRE v1.4.2](https://physionet.org/content/inspire/1.4.2/), DOI
  10.13026/1eay-yc85: perioperative data, including neurosurgery cases, are
  described publicly, but PhysioNet requires credentialing, training and a
  signed data-use agreement. It does not meet the current open-data criterion;
  frozen-task compatibility and patient non-overlap are not established.
- [HeMoVal study data](https://doi.org/10.5281/zenodo.6609707), CC BY 4.0:
  the clinical file and README were acquired under ignored `datasets/hemoval/`.
  Header-only intake found sex and an IVH field but no clearly identified
  admission sedation, discharge infarct or discharge infection fields. The
  source describes daily secondary brain injury and catheter-related infection;
  equivalence to the frozen discharge outcomes is unestablished. The published
  recruitment periods are 2011–2016 for EARLYDRAIN and 2021–2024 for HeMoVal,
  supporting distinct episodes but not proving distinct patients. Sites are
  masked and the source contains repeated instruments. No-go for the frozen
  tasks. At that intake stage individual outcomes had not been inspected;
  subsequent analyses inspected HeMoVal outcomes. See the local analysis log.
- [Zurich longitudinal SAH metadata](https://doi.org/10.5281/zenodo.12635089):
  the open record explicitly says the patient data are not public and require
  ethics approval and a data-transfer agreement. It does not meet the requested
  openly available source criterion.
- [Angiographically negative SAH supplementary material](https://doi.org/10.5061/dryad.tq1dk2m):
  the Dryad record describes only supplementary tables, not a patient-level
  cohort suitable for the evaluator. Its abstract describes radiographic
  infarction but does not establish the frozen predictor or endpoint mappings.
- [SAHemorrhage in NeuroDataSets](https://rdrr.io/cran/NeuroDataSets/man/SAHemorrhage_df.html):
  documentation lists seven fields, including sex and six-month outcome, but
  none of the frozen discharge tasks' other fields. The page attributes it to
  another R package; original cohort provenance and patient independence remain
  unresolved. It is not suitable for the frozen evaluation.

- [Neurological Emergencies Outcomes at NYU](https://datacatalog.med.nyu.edu/dataset/10330):
  the catalog describes adult intracerebral- and subarachnoid-hemorrhage
  admissions with demographics, admission examination, CT/angiogram results,
  hospital complications and discharge mRS. The study is intended to examine
  infection after treatment and long-term outcomes. It is a strong metadata
  match for a richer study, but access requires an application and author
  approval; no patient data were downloaded or inspected. The catalog does not
  establish the exact frozen sedation, discharge-infarct and discharge-
  infection mappings or patient-level non-overlap, so it is pending rather
  than a ready independent reference.

- [MIMIC-IV-Ext MIMIC Note Extract](https://physionet.org/content/mimic-iv-ext-note-extract/1.0/):
  public metadata describe 300,720 admissions and structured sex,
  discharge-condition and discharge-diagnosis tables. Its documented fields do
  not establish the frozen admission sedation, initial CT IVH, discharge
  infarct and discharge infection definitions together. It is not suitable
  without a separately frozen task and mapping review.

When a newly offered or otherwise justified candidate is considered, examine its
source documentation and schema without inspecting patient outcome values,
establish the study design and reserve patients before model selection, and
verify permission and overlap. The user previously stopped the open-ended
source search and later explicitly requested that it resume. Record retrieval
date, source license and SHA-256 for any dataset actually downloaded under
`datasets/`; metadata-only leads do not authorize downloading or outcome
inspection.
