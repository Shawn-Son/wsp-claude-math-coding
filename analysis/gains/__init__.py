"""Where do the math gains come from? Exploratory analyses of 2026-12-22 and 23, made after all results had been
seen (docs/analysis-plan.md, addition of 2026-12-22). Results: results/gains/.

    python -m analysis.gains              every step; reads the raw outputs under runs/ (about 3 minutes)
    python -m analysis.gains --tables     only what follows from the per-answer files in results/gains/ (under a
                                          minute); works from a clone of the repository

loops              where the verbatim loop of a cut answer starts
stated_answers     the last answer that a cut answer stated before its loop, graded; credited scores
equal_length       the same at equal length; splits every gain into finishing, longer and sooner
written_by_length  the split again, counting every right result that is written down, called the answer or not
rule_variants      credited scores under other versions of the rule
wait_words         "Wait" per 1,000 words, loops left out
robustness         the split of the unedited model against itself; thinking on common problems; single positions of
                   the teacher-forcing check; coding gains without the problems that an editor recalled
edits              number and norm of the changed weights, counted from the checkpoint files
"""
