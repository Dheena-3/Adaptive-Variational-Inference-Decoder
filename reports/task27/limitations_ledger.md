# Task 27 — Limitations and Evidence Ledger

Purpose: Record what the current evidence establishes, what remains uncertain, and what must be checked before manuscript approval.

| ID | Area | Current evidence / limitation | Required action | Status |
|---|---|---|---|---|
| L1 | d=5 coset/oracle | d=5 oracle assumptions have not yet been verified in the evidence reviewed for this draft. | Dhaya to validate the d=5 assumptions or explicitly limit the exact-oracle claim to d=3. | Open |
| L2 | Readout | V2 readout configuration and results have not yet been verified. | Locate raw outputs, configuration, run ID and analysis. | Open |
| L3 | Delay and recovery | V1 QEMU/HAL records were identified, but actual injected-delay and recovery measurements still need extraction. These records are not V2 d=5/readout evidence. | Record injected delay, timebase, recovery measurement, source run and version. | Open |
| L4 | Independent reruns | Independent rerun results and the pre-registered final statistical analysis have not yet been confirmed. | Obtain rerun logs, raw data, statistical plan and reviewer confirmation. | Open |
| L5 | Figure traceability | Summary values are available, but every figure still needs a verified link to its raw CSV/JSON and run ID. | Complete the figure-source register and regenerate figures from source data. | Open |
| L6 | Adverse cases | Hot-single results show that adaptation can perform worse in some tested conditions. | Retain adverse results in the manuscript and avoid universal improvement claims. | Must be reported |
| L7 | Hardware evidence | Simulation-derived RTL cycle counts do not establish physical FPGA timing. | Label simulation and hardware evidence separately; do not claim measured silicon timing without board evidence. | Limitation |
| L8 | Calibration and leakage | Calibration must remain a separately identified optional mode; no live logical-bit oracle should be implied. | Verify data separation, calibration cost, fallback and no-label-leakage evidence. | Open |

## Approval checklist

- [ ] d=5 oracle assumptions validated, or exact-oracle scope explicitly limited to d=3.
- [ ] Readout configuration and raw results checked.
- [ ] Delay, timebase and recovery measurements traced to source runs.
- [ ] Independent reruns and pre-registered statistics reviewed.
- [ ] Every figure and table mapped to raw data and run ID.
- [ ] Positive and adverse results both represented.
- [ ] Simulation-derived timing clearly distinguished from physical hardware timing.
- [ ] Limitations reviewed by the responsible team members.
- [ ] Dr. Jain's review and approval outcome recorded.

## Review record

Reviewer:
Review date:
Decision: Pending
Required corrections:
Evidence or commit reviewed:


## Additional verification finding — Sachin Stim demonstration

Source: verification/sachin/stim_demo/avid_stim.py

Verified from source inspection:
- The circuit builder is named build_one_round(theta).
- Its docstring describes a nine-qubit code-capacity circuit with Z/ZZ noise and ideal X-check readout.
- It defines four X-check detector outcomes and logical observable X0*X3*X6.
- The sampling function compiles a detector sampler and converts four detector bits into a 4-bit syndrome index.

Interpretation:
- This is evidence of a one-round code-capacity Stim demonstration.
- It is not evidence of a distance-5 implementation.
- It is not evidence of four-round noisy measurement validation.
- Do not use this demonstration as a substitute for the required V2 d=5/readout experiment.

Status: Verified source-code scope; experiment-level d=5/readout acceptance remains open.
