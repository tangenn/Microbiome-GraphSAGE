# Experiment 01 — Baseline Comparison (Tabular vs GraphSAGE)

**Date:** 2026-02-12  
**Dataset:** GDMicro_T2D  
**Samples:** 363  
**Features:** 932 (OTU genus/family sum)  
**Split:** Stratified train/val/test (seed=22)

---

## Objective

Compare tabular baselines (XGBoost, MLP) with GraphSAGE using a kNN graph to evaluate whether modeling inter-sample similarity improves disease classification performance.

---

## 1. XGBoost Baseline

**Key Hyperparameters**
- learning_rate = 0.03  
- max_depth = 4  
- subsample = 0.8  
- colsample_bytree = 0.8  
- n_estimators selected via validation → 212  

**Test Results**
- AUC: 0.667  
- Accuracy: ~0.63  
- F1: ~0.51  

---

## 2. MLP Baseline

**Architecture**
- 932 → 256 → 256 → 2
- ReLU activation
- Dropout = 0.3

**Training**
- Optimizer: AdamW
- lr = 1e-3
- weight_decay = 1e-4
- Early stopping (patience = 25)

**Test Results**
- AUC: ~0.630  
- Accuracy: ~0.57  
- F1: ~0.49  

---

## 3. GraphSAGE (kNN Graph)

**Graph Construction**
- kNN graph (k = 10)  
- Distance metric: cosine  
- Symmetrized adjacency  
- Train graph induced from training nodes only (no leakage)  

**Model Hyperparameters**
- embed_dim = 64  
- num_layers = 2  
- lr = 0.001  
- Early stopping (patience = 10)  

**Test Results**
- AUC: 0.733  
- Accuracy: ~0.685  
- F1: ~0.549  

---

## Summary

| Model      | Graph Used | Test AUC |
|------------|------------|----------|
| XGBoost    | No         | 0.667 |
| MLP        | No         | 0.630 |
| GraphSAGE  | kNN (k=10, cosine) | **0.733** |

---

## Conclusion

GraphSAGE outperforms tabular baselines on the same split (+0.066 AUC over XGBoost).  
This suggests that incorporating sample-to-sample similarity via graph structure provides additional predictive signal in microbiome data.