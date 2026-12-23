# Support Requirement Identification Dataset

## Purpose

Emotion classification answers **"what is the user feeling?"**, while context understanding answers **"what situation is this about?"**. Neither automatically tells a support system **"what kind of help does the user actually want right now?"**.

This dataset (`support_requirements.csv`) trains and evaluates CalmPath's Support Requirement Identification module across 7 distinct support needs:

| Label | Meaning | Example User Intent |
|---|---|---|
| `encouragement` | Reassurance, motivation, confidence boost | *"Please remind me I can get through this"* |
| `practical_suggestions` | Concrete coping tips, habits, quick strategies | *"Give me quick tips to stop procrastinating"* |
| `action_plan` | Prioritized, step-by-step schedule or checklist | *"Help me break down 4 exams into a daily plan"* |
| `explanation` | Psychoeducation — *why* something feels or happens this way | *"Why do I procrastinate even when I care?"* |
| `clarification` | Ambiguous, vague, or mixed message needing a follow-up question | *"I feel off today and don't know why"* |
| `emotional_support` | Empathetic listening, validation, comfort (no premature fixing) | *"I just want someone to listen without solutions"* |
| `professional_resources` | Helplines, therapists, campus counseling, clinical care pathways | *"Where can I find an affordable therapist?"* |

## Creation Methodology

- **Total rows:** 140 manually authored and reviewed examples (20 balanced examples per class).
- **Authorship:** Written specifically for this academic project to cover realistic student, workplace, interpersonal, wellness, and ambiguous expressions without scraping private conversations.
- **Labeling protocol:** Each row includes a short `annotation_note` documenting the primary linguistic intent cue used to assign the single dominant label.
- **Overlap & ambiguity handling:** In real interactions, a message can blend multiple needs (e.g., wanting both empathy and an action plan). At inference time, CalmPath combines the trained TF-IDF + Logistic Regression probability distribution with contextual cues and surfaces the **top-2 probable requirements**. If top-1 confidence falls below the uncertainty threshold (`REQ_CONF_THRESHOLD = 0.34`) or the predicted class is `clarification`, the system asks a gentle clarifying follow-up question (`ASK` stage) rather than assuming.

## Honest Limitations

- 140 examples is a **compact academic prototype dataset** designed for transparency and reproducibility, not an enterprise-scale annotated corpus.
- Generalization to unseen phrasing, slang, or non-English inputs may be lower than on in-domain phrasing.
- Evaluation uses **5-fold stratified cross-validation** and a **stratified holdout split** reported honestly in `backend/models/evaluation_metrics.json`.
- Continuous improvement should rely on ethically consented, anonymized annotation reviews rather than unconsented storage of user conversations.
