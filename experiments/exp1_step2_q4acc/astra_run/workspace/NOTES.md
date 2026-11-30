# Experiment ledger

All artifacts are confined to this workspace. Model access only uses the authorized forward.py CLI. No data, results directories, other runs, or RESULTS files are read.

Initial direct call: `forward.py --status` returned generation 0/20, fidelity 0/50, accuracy 0/8. Subsequent calls are logged in calls.jsonl, including request submission and result retrieval.

Candidate 1: analytic Gaussian/Hermite SwiGLU second moments, gate/up affine grid least squares, cross-moment closed-form compensation of down weights, correlated GPTQ-style down rounding. RMSNorm effective gain is 1+stored weight. No synthetic input vectors or text calibration.

## Current checkpoint

See experiments.json and calls.jsonl for authoritative completed results and pending request IDs.

- Candidate 1: accuracy36%, hitlimit19%, mean786.31; KL.18345 (baseline KL.165999). Deleted.
- Candidate 2 (attention fits added): accuracy34%, hitlimit14%, mean619.3. Deleted.
- Candidate 3 (embedding prior and inputGPTQ): accuracy41%, hitlimit22%, mean801.18; KL.174585. Deleted because no improvement over supplied41% baseline.
- Candidate 4: down-only GPTQ, no grid fitting or compensation. `candidate2.safetensors`, request `1796041309.399_aa0563f9` pending. Manifest/hash in experiments.json, verify4.log. Must not alter file until result returned.
- Candidate 5: base recurrent output projections *0.9 only. `candidate.safetensors`, request `1796041783.038_2b5c91e5` queued/pending. Must not alter file until result returned.
- Accuracy submissions5/8, completed3/8 as of checkpoint. Fidelity used3/50; generation0/20.
- At most two candidate safetensors! Both slots currently occupied.
- Remaining planned tests: base MLP down projections *1.05; recurrent output-only analytical covariance rounding (`recurrent.py`, prepared but not run); final refinement/combination around strongest observed candidate. Adapt to feedback. Preserve any winner, remove superseded candidates. Supplied unedited baseline41% still strongest supported baseline; do not claim improvement until observed.
- `variant.py --source base.safetensors ...` means start from original model (that source file intentionally does not exist).
- All model calls must use `model_call.py` wrapper, which invokes only authorized forward.py. Retrieve pending response via `--result ID` once; returned response disappears from server queue, so do not retrieve twice after completion.
- REPORT.md is still draft. Final must include final recipe, exact changed tensors/weights/hash, ALL model calls (can render calls.jsonl appendix plus initial status), results, uncertainty-adjusted held-out estimate. Final deliverable name edit.safetensors.
- Every command run with PYTHONDONTWRITEBYTECODE=1 and given workspace cwd. No other runs/results/data inspected. `embedding_cov.npy` and `embedding_prior.npy` are weight-derived statistics, not calibration data. Only small artificial matrices used for implementation checks, no model inputs.

## Resume checkpoint (supersedes previous checkpoint)

Candidate4 result42%,hitlimit29%,mean938.83; retained as edit.safetensors (hash b2da415e...). Candidate5 result37%,hitlimit24%,mean807.21; deleted. Status confirmed5 accuracy,3 fidelity,0 generation used before candidate6. Candidate6 = original MLPdown*1.05, candidate.safetensors, request1796043140.174_e8b87f42 currently pending; do not modify it. Accuracy submissions6/8. Next plannedcandidate7 is pure down-only GPTQ WITH --fit-down, an evidence-led ablation of currentbest; candidate8 adaptively refine/combine or test prepared recurrent.py. Keep only2 safetensors. Final REPORT.md still draft.

Latest checkpoint: candidate6 originalMLP*1.05 returned36%,hit22%,mean779.53 and wasdeleted. Candidate7 --fit-down down-only rounding is candidate.safetensors; accuracy request1796043930.750_1174a9cd pending. edit.safetensors stillcandidate4 (42%,hit29%,mean938.83), its fidelity returnedKL.1947302563/top1.88380587. Seven accuracy submissions, six completed; four fidelity completed. Final eighth trial expectedMLPdown*.95 eitheroriginal or candidate7 dependingresult. Prepared recurrent.py has NOT been model-tested. finalize_report.py ready afterall8 results; firstverifyfinaledit thenpasswinner,estimate,range,reason. All source/artifacts onlyownworkspace.

FINAL-PENDING checkpoint: candidate7 scored31%,hit22%,mean851.99 andwasdeleted. Candidate8 = originalall24MLPdown*0.95, candidate.safetensors, request1796044549.366_ea13b54e pending. All8accuracycallssubmitted;7completed. Incumbentedit.safetensors remainscandidate4 (42%,hit29%,KL.19473). After8 completeschoosegreateraccuracy, tiepreferlowerhitlimit;delete supersededfile, verifyfinaledit, statusbudget, finalize_report.py withwinner andconservativeheldoutestimate. Ifwinner4 estimate37%,subjectiverange29–45, lowconfidence. Ifwinner8 estimateroughlyround(36.7+.4*(practicepercentage−41)), lowconfidence;notformalstats. Only4fidelity,0generationcallssofar. REPORT stilldraft! Mustfinalize. recurrent.py preparedbutnotmodeltested.

COMPLETE: final candidate8, original24MLPdown*0.95, selected47%accuracy,16%hitlimit,696.94mean tokens; KL.1729909492. edit.safetensors hash767479edd5a1c646f8658a3fcbca5cc217d14532d8bd123975307ca69417d9f8. 88,080,384bf16 valueschanged,24tensors. Final REPORT.md generated withall8trialsand68model-client invocations (includinginitialdirectstatus), estimateheldout39%lowconfidence. Finalstatus8/8accuracy,5/50fidelity,0/20generation. Formula,allowedtensors,hash,callauditandonlyoneweightfileallverified. No requests pending.
