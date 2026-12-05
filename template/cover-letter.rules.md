# Cover Letter Generation & Validation Rules

All code, configuration, templates, and rules are maintained in English only. Generated cover letters follow the language of the target job posting (`de` or `en`).

---

## 1. Strict 1-Page Budget (`MAX_PAGES = 1`)

Rendered `cover_letter.docx` (A4, margins `T=45mm, B=20mm, L=25mm, R=20mm`, `Calibri 11pt`) must **never** exceed 1 single A4 page.

- **Global character cap (including header, anchors, and sign-off, after stripping `[FACT-n]` tags):** `<= 2100` characters.
- **Total body word budget (body sections combined, after stripping `[FACT-n]` tags):** target `200–300` words, hard cap `<= 300` words.
- **Estimated rendered line cap on A4:** `<= 49` lines (`27` structural/spacing lines + wrapped body lines within `232 mm` printable height at Calibri `11 pt`).

### Per-Slot Maximum Character Caps (after stripping `[FACT-n]`)

- `company_name`: `80`
- `department_name`: `80`
- `contact_person`: `80`
- `company_street`: `80`
- `postal_code`: `16`
- `city`: `60`
- `current_date`: `32`
- `job_title`: `80`
- `reference_and_source_line`: `100`
- `salutation`: `80`
- `opening_hook`: `220`
- `academic_skill_bridge`: `240`
- `practical_experience_paragraph`: `450`
- `company_fit_value_paragraph`: `380`
- `closing_availability_and_cta`: `200`

---

## 2. Fact Grounding & Citations (Zero Hallucination)

- Every factual sentence in dynamic body slots (`opening_hook`, `academic_skill_bridge`, `practical_experience_paragraph`, `company_fit_value_paragraph`, plus any factual sentence in `closing_availability_and_cta`) must cite at least one confirmed `[FACT-n]` from `data/facts.json`.
- Cited `[FACT-n]` IDs must exist in `data/facts.json` and have `confirmed: true`.
- Every numeric value (year, grade, percentage, GPA, latency, duration, headcount, hours) in a dynamic factual sentence must match a number present in its cited `[FACT-n]` facts.
- Every factual sentence must show grounded lexical overlap with its cited `[FACT-n]` texts (no mismatched or fabricated claims).
- Unresolved draft placeholders (`{{...}}`, `[[...]]`) are forbidden in final output.
- Salary expectations must be **omitted** unless explicitly requested in the job posting.

---

## 3. Language & Privacy Policy

- Match the job posting language:
  - German postings (`lang: "de"`): use the locked German layout (`Bewerbung als`, `Mit freundlichen Grüßen`, `Anlagen`).
  - English-only postings (`lang: "en"`): use the locked English layout (`Application for`, `Sincerely,`, `Attachments`).
- Personal contact PII (emails, phone numbers, home street addresses) must never appear inside dynamic body slots.

---

## 4. Style & Banned Hedging / AI Clichés

### Forbidden German Hedging Subjunctives
`würde`, `würden`, `könnte`, `könnten`, `hätte`, `hätten`, `möchte`, `möchten`, `dürfte`, `dürften`, `sollte`, `sollten`

### Forbidden English Hedging Phrases
`would like to`, `could potentially`, `might be able to`, `hopefully`

### Forbidden AI Clichés (German & English)
- `mit großem interesse habe ich`
- `hiermit bewerbe ich mich`
- `über den tellerrand`
- `hands-on-mentalität`
- `dynamisches team`
- `teamfähig und kommunikativ`
- `i am thrilled to apply`
- `i am excited to apply`
- `passionate self-starter`
- `fast-paced environment`
- `leverage synergies`
- `delve`
- `spearheaded`

### Closing CTA Requirement (`closing_availability_and_cta`)
Use direct, active, confident phrasing (e.g., `"Über die Einladung zu einem persönlichen Gespräch freue ich mich sehr."` or `"I look forward to discussing my contribution in an interview."`) with zero subjunctive hedging.
