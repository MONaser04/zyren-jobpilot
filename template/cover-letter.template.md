# Cover Letter Template Contract (`cover_letter_template.docx`)

**Target Word Template:** `/workspace/template/cover_letter_template.docx` (A4 `210.0 x 297.0 mm`, margins `T=45.0 mm, B=20.0 mm, L=25.0 mm, R=20.0 mm`, font `Calibri 11pt`, subject `Calibri 14pt Bold`, `Anlagen`/`Attachments` `Calibri 11pt Bold`, embedded signature placeholder `word/media/image1.jpeg`).

The section order below is **locked**. Gate 1 (`scripts/check_letter.py`) rejects any draft that renames, omits, adds, or reorders sections or alters locked anchor text.

Sender identity fields (`{{candidate_name}}`, `{{candidate_header}}`, `{{sender_city}}`) are populated automatically at export time from `config/settings.json` (`profile.displayName`, `profile.headerLine`, `profile.senderCity`). The LLM populates only the 15 job- and evidence-specific placeholders listed at the bottom of this file.

---

## Locked Section Order

1. `recipient_and_date`
2. `subject_and_reference`
3. `salutation`
4. `opening_and_academic_status`
5. `academic_foundation_and_skill_bridge`
6. `practical_experience`
7. `company_fit_and_value`
8. `availability_and_closing_cta`
9. `signoff_and_attachments`

---

## German Layout (`lang: de`, default for German job postings)

### 1. `recipient_and_date`
```text
{{company_name}}
{{department_name}}
{{contact_person}}
{{company_street}}
{{postal_code}} {{city}}
{{current_date}}
```

### 2. `subject_and_reference`
```text
Bewerbung als {{job_title}}
{{reference_and_source_line}}
```

### 3. `salutation`
```text
{{salutation}}
```

### 4. `opening_and_academic_status`
```text
{{opening_hook}}
```

### 5. `academic_foundation_and_skill_bridge`
```text
{{academic_skill_bridge}}
```

### 6. `practical_experience`
```text
{{practical_experience_paragraph}}
```

### 7. `company_fit_and_value`
```text
{{company_fit_value_paragraph}}
```

### 8. `availability_and_closing_cta`
```text
{{closing_availability_and_cta}}
```

### 9. `signoff_and_attachments`
```text
Mit freundlichen Grüßen
[Embedded Signature Image: word/media/image1.jpeg]
{{candidate_name}}
Anlagen
```

---

## English Layout (`lang: en`, when job posting is English-only)

### 1. `recipient_and_date`
```text
{{company_name}}
{{department_name}}
{{contact_person}}
{{company_street}}
{{postal_code}} {{city}}
{{current_date}}
```

### 2. `subject_and_reference`
```text
Application for {{job_title}}
{{reference_and_source_line}}
```

### 3. `salutation`
```text
{{salutation}}
```

### 4. `opening_and_academic_status`
```text
{{opening_hook}}
```

### 5. `academic_foundation_and_skill_bridge`
```text
{{academic_skill_bridge}}
```

### 6. `practical_experience`
```text
{{practical_experience_paragraph}}
```

### 7. `company_fit_and_value`
```text
{{company_fit_value_paragraph}}
```

### 8. `availability_and_closing_cta`
```text
{{closing_availability_and_cta}}
```

### 9. `signoff_and_attachments`
```text
Sincerely,
[Embedded Signature Image: word/media/image1.jpeg]
{{candidate_name}}
Attachments
```

---

## Required 15 Draft Placeholders

1. `company_name`
2. `department_name`
3. `contact_person`
4. `company_street`
5. `postal_code`
6. `city`
7. `current_date`
8. `job_title`
9. `reference_and_source_line`
10. `salutation`
11. `opening_hook`
12. `academic_skill_bridge`
13. `practical_experience_paragraph`
14. `company_fit_value_paragraph`
15. `closing_availability_and_cta`
