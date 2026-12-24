# Brain MRI Review Assistant — Method & Results

- **Model & Split:** ResNet50 transfer learning on open brain MRI dataset; 857 unseen test slices (Accuracy: 0.9942).
- **Error Audit:** False Positives = 1, False Negatives = 4.
- **Summary & Judge:** Grounded draft summaries scored on 1–5 rubric (Judge mean: 4.8/5.0, Manual mean: 5.0/5.0, Agreement: 100.0%).
- **Rubric Revision:** Revised rubric to penalize any summary that claims tumor subtypes (glioma/meningioma/pituitary) or omits radiologist-in-the-loop disclaimer.
- **Limitations & Final Call:** Screening aid only; cannot diagnose, subtype tumors, or generalize to unseen scanners/protocols. A radiologist makes the final call.
