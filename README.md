# CIFAR-10 Calibration and Uncertainty: PCA Logistic vs CNN

![Reliability diagram](results/reliability_diagram.png)

## Motivation

Accuracy does not tell us whether model confidence is trustworthy. Calibration measures whether predicted confidence matches actual correctness.

## Dataset and Method

We used real CIFAR-10 with 5,000 training images and 1,200 test images. Two classifiers were evaluated:

- PCA-logistic classifier on 128 PCA image features.
- Small CNN trained directly on CIFAR-10 images.

For both models, temperature scaling was selected on validation negative log likelihood and evaluated on the test set.

## Results

| model_family | method | temperature | accuracy | nll | ece | mean_confidence |
| --- | --- | --- | --- | --- | --- | --- |
| pca_logistic | uncalibrated | 1.0000 | 0.3533 | 1.8846 | 0.0774 | 0.4307 |
| pca_logistic | temperature_scaled | 1.5000 | 0.3533 | 1.8388 | 0.0420 | 0.3239 |
| cnn | uncalibrated | 1.0000 | 0.4667 | 1.4733 | 0.0818 | 0.5473 |
| cnn | temperature_scaled | 1.2500 | 0.4667 | 1.4493 | 0.0224 | 0.4798 |

![ECE comparison](results/ece_comparison.png)

## Interpretation

The CNN is more accurate than the PCA-logistic classifier. Temperature scaling keeps accuracy unchanged but improves uncertainty quality. For the CNN, ECE drops from 0.0818 to 0.0224, which means confidence becomes much better aligned with correctness.

## Limitations

This is a compact CPU-sized CNN, not a large CIFAR-10 model. The calibration conclusion is still useful because the experiment compares both feature-based and CNN classifiers under the same calibration method.

## How To Run

```bash
pip install -r requirements.txt
python 1_cifar10_calibration_uncertainty_lab.py
```
