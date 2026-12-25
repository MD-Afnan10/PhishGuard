---
license: mit
task_categories:
- text-classification
language:
- bn
- en
tags:
- smishing
- phishing
- sms
- multilingual
- bengali
- banglish
- code-mixed
- cybersecurity
pretty_name: Bengali SMS Smishing Dataset
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
  - split: test
    path: data/test-*
dataset_info:
  features:
  - name: label
    dtype: string
  - name: text
    dtype: string
  - name: source
    dtype: string
  splits:
  - name: train
    num_bytes: 760631
    num_examples: 4903
  - name: validation
    num_bytes: 113626
    num_examples: 701
  - name: test
    num_bytes: 220750
    num_examples: 1401
  download_size: 582088
  dataset_size: 1095007
---

# Bengali SMS Smishing Dataset

A multilingual SMS dataset for phishing (smishing) detection, covering Bengali, English, Banglish, and Code-Mixed linguistic varieties. Developed as part of the **SmishDetect-LLM** research framework.

**Hugging Face:** [shariul-islam/bengali-sms-smishing-dataset](https://huggingface.co/datasets/shariul-islam/bengali-sms-smishing-dataset)

---

## Dataset Summary

This dataset contains **7,005 SMS messages** annotated across three classification categories and four linguistic varieties. It is the first publicly available smishing dataset to cover Banglish and Code-Mixed SMS alongside Bengali and English, making it uniquely suited for multilingual cybersecurity research.

---

## Dataset Statistics

### Splits

| Split | Examples | Size |
|-------|----------|------|
| Train | 4,903 | ~743 KB |
| Validation | 701 | ~111 KB |
| Test | 1,401 | ~216 KB |
| **Total** | **7,005** | **~1.2 MB** |

The corpus is partitioned with an 80/20 train–test ratio (1,401 messages held out for testing). A separate validation set is held out from the **training** partition for model selection and early stopping; it is **disjoint from the test set**. All three splits are mutually disjoint and were produced by stratified sampling on the combination of linguistic variety and class label (random seed 42), ensuring proportional representation of all four varieties and three categories in every split.

### Labels

Each message is assigned one of three categories:

| Label | Description |
|-------|-------------|
| `smish` | Fraudulent SMS designed to deceive recipients into revealing sensitive information or clicking malicious links |
| `promo` | Legitimate marketing or commercial SMS messages |
| `normal` | Regular, benign SMS messages with no malicious or promotional intent |

### Linguistic Varieties

| Variety | Description |
|---------|-------------|
| **Bengali** | SMS messages written in native Bengali (Bangla) script |
| **English** | SMS messages written in standard English |
| **Banglish** | Bengali language content written using Roman/Latin script |
| **Code-Mixed** | Messages that mix Bengali and English within the same text |

---

## Dataset Structure

### Features

```python