# One-Page Report: CIFAR-10 Calibration with PCA Logistic and CNN Models

## Motivation

We evaluated whether model confidence matches model correctness, not only whether predictions are accurate.

## Dataset and Method

The experiment used real CIFAR-10 with 5,000 training images and 1,200 test images. We compared a PCA-logistic classifier and a small CNN. Temperature scaling was selected on validation NLL.

## Results

The PCA-logistic model kept 0.3533 accuracy after calibration, while ECE improved from 0.0774 to 0.0420. The CNN kept 0.4667 accuracy, while ECE improved from 0.0818 to 0.0224.

## Interpretation

The CNN is stronger for classification, and temperature scaling improves confidence quality for both model families. Calibration changes probabilities, not predicted classes, so accuracy stays fixed while NLL and ECE improve.

## Conclusion

The upgraded project is stronger because it compares calibration on both a feature-based model and a CNN. It shows that uncertainty quality should be evaluated separately from accuracy.
