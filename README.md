# Grokking-project
**Result:** across all three methods, train_acc and val_acc degrade *together*
as compression strength increases — at no point does val_acc rise while
train_acc stays high. Mild compression (8-bit quantization, 10% pruning,
75%-rank SVD) is lossless (both accuracies match baseline ~26%); beyond a
threshold (6-bit / 30% sparsity / 50%-rank) both collapse together toward
chance level (~1/113). See [`results/phase2_compression.csv`](results/phase2_compression.csv)
for the full sweep.

**Conclusion:** naive, one-shot post-hoc compression of a frozen memorized
checkpoint does *not* induce generalization in this setup — it destroys the
memorized solution rather than revealing a simpler, generalizing one
underneath it. This refines the "compression causes grokking" hypothesis:
the simplicity pressure that drives grokking appears to act through
*training dynamics* (weight decay shaping gradient updates over many steps),
not through compression applied to a static snapshot after training stops.
A natural follow-up (not run here) would be compression-*aware* continued
training — e.g. pruning or quantizing the epoch-8000 checkpoint and then
resuming optimization under that constraint — which is a more direct test of
whether compression pressure *during* training accelerates grokking.
