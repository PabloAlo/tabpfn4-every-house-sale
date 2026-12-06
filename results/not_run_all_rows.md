# XGBoost and Random Forest on all 29.4M earlier sales: not run

Each run was started under an 8 GB memory cap (a systemd scope with `MemoryMax=8G`, no swap) and the
kernel stopped it for exceeding the cap within seconds. From the user journal (host name removed):

| Run | Started (CET) | Journal |
|---|---|---|
| XGBoost, history columns, all rows | 2026-12-06 01:31:50 | 01:31:58 `run-r7fe2….scope: Failed with result 'oom-kill'` |
| Random Forest, history columns, all rows | 01:32:45 | 01:32:49 `run-rd422….scope: Failed with result 'oom-kill'`, exit 1 |
| Random Forest, register columns, all rows | 01:32:49 | 01:32:51 `run-rc32a….scope: Failed with result 'oom-kill'`, exit 1 |

Likely causes: the scikit-learn wrapper of XGBoost copies the training rows; scikit-learn's Random Forest
builds a sample-weight vector as long as the whole table for every tree, 16 trees at a time. The
XGBoost run with the register columns was not attempted.
