# IDEA / SHELF Workshops, Facilitator Feedback, Calibration Scoring & I/O

```@meta
CurrentModule = ExpertElicitation
```

## Workshop & Question Data Model

```@docs
ElicitationQuestion
ExpertProfile
ElicitationWorkshop
record_response!
workshop_responses
```

## RFC-4180 CSV, JSON and `Tables.jl` I/O

```@docs
write_idea_template_csv
read_idea_responses_csv
import_idea_csv!
write_idea_responses_csv
write_workshop_json
read_workshop_json
idea_estimates_from_table
```

## Facilitator Feedback Reports (Hemming et al. 2018 *MEE*)

```@docs
WorkshopFeedbackReport
facilitator_feedback_report
render_feedback_markdown
```

## Calibration Scoring & Performance-Weighted IDEA (Hemming et al. 2018 *PLOS ONE*)

```@docs
ExpertIDEAScore
IDEATargetComparison
IDEAScorecard
score_idea_panel
```

## Round 1 → Round 2 Behavioral Convergence & Herding Diagnostics

```@docs
QuestionRoundDiagnostic
IDEARoundDiagnostics
idea_round_diagnostics
```
