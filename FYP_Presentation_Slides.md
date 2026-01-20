# BCI Motor Imagery Classification System
## Final Year Project Presentation

**Team Members:** Usman Tariq | Jawad Saleem | Saad Abrar

---

## Slide 1: Project Overview (1 min)

### FYP Goals & Objectives

**Primary Goal:** Develop a real-time Brain-Computer Interface for motor imagery classification

**Key Objectives:**
- ✅ Record EEG signals from motor cortex during hand imagery tasks
- ✅ Train subject-specific classification models using FBCSP+LDA
- ✅ Achieve real-time classification (<1 second latency)
- ✅ Enable thought-based control applications

**Application Domains:**
- Assistive technology for paralyzed individuals
- Neurorehabilitation
- Gaming and VR control

---

## Slide 2: Addressing Faculty Feedback (2 min)

### Question 1: Why Only C3, C4, Cz for Hand Imagery?

**Neurophysiological Justification:**
- **C3, C4** positioned directly over **primary motor cortex (M1)**
- **Cz** covers supplementary motor area (SMA)
- Hand motor imagery produces **Event-Related Desynchronization (ERD)** strongest at these locations

**Evidence from Recent Literature:**

| Study | Finding | Accuracy |
|-------|---------|----------|
| Bouchane et al. (2025) | C3, C4, Cz only for L/R hand MI | **89.24%** |
| Wang & Wang (2025) | SHAP analysis identifies C3/C4 as dominant | N/A |
| Xu et al. (2018) | Wavelet-CNN on C3, Cz, C4 | **~90%** |

**Key Insight:** Motor imagery activity is **highly localized** to sensorimotor cortex

---

## Slide 3: Why NOT More Channels? (1.5 min)

### Evidence: More Electrodes ≠ Better Performance

**Recent Research Findings:**

📊 **Yazici et al. (Brain Sciences, 2025)**
- Increased electrodes from 61 → 118
- **Result:** No improvement; sometimes WORSE accuracy

📊 **Suwannarat et al. (Electronics, 2024)**
- No performance gain beyond 9–11 electrodes
- Minimal sets around C3/Cz/C4 often **sufficient**

📊 **Lun et al. (Frontiers, 2020)**
- Achieved **98.6% accuracy** using only FC3–FC4 pair
- Demonstrates fewer electrodes can outperform

**Why This Happens:**
1. **Curse of Dimensionality** → Overfitting with small datasets
2. **Irrelevant Features** → Non-motor regions add noise
3. **Computational Cost** → More channels = slower processing

---

## Slide 4: Frequency Band Specificity (1 min)

### Where Does Hand Motor Imagery Occur?

**EEG Rhythms in Motor Cortex:**

| Frequency Band | Name | Role in Motor Imagery |
|----------------|------|----------------------|
| **8–12 Hz** | **Mu (µ)** | ⭐ **PRIMARY** MI marker (ERD) |
| **13–30 Hz** | **Beta (β)** | ⭐ **SECONDARY** MI marker |
| 4–7 Hz | Theta | Minimal involvement |
| 30–40 Hz | Gamma | Occasionally helpful |

**Our Filter Bank Settings:**
```
Bands: [(4,8), (8,12), (12,16), (16,20), (20,30)] Hz
```

**Why Multiple Bands?**
- Motor imagery affects **both Mu and Beta** rhythms
- Different subjects show stronger ERD in different sub-bands
- Filter Bank CSP captures optimal combination

---

## Slide 5: Why FBCSP+LDA Instead of Deep Learning? (1.5 min)

### Algorithm Comparison: FBCSP+LDA vs. EEGNet

**Decision Criteria:**

| Factor | FBCSP + LDA | EEGNet (Deep Learning) |
|--------|-------------|------------------------|
| **Data Requirements** | ✅ Works with <200 trials | ❌ Needs 1000+ trials |
| **Training Time** | ✅ Seconds (CPU) | ❌ Minutes (GPU required) |
| **Interpretability** | ✅ CSP filters show brain patterns | ❌ Black box |
| **Subject-Specific** | ✅ Excellent | ⚠️ Better for cross-subject |
| **Real-Time Latency** | ✅ <100ms | ⚠️ Higher |
| **Overfitting Risk** | ✅ Low with regularization | ❌ High on small data |

**Supporting Research:**

📄 **Miao et al. (2025) - ArXiv Preprint**
> "FBCSP approaches performed better for **within-subject accuracy**. Deep Learning requires massive datasets to converge."

📄 **Lotte et al. (2018) - Comprehensive Review**
> "FBCSP+LDA remains the **gold standard benchmark**. Spatial filters are interpretable—you can verify the model learns motor imagery, not artifacts."

---

## Slide 6: Work Done Since Previous Evaluation (2 min)

### Completed Milestones

**1. Data Collection (5 Subjects)**
- ✅ Subject S02, S03, S04, S05, S06 recorded
- ✅ 80 trials per subject (40 hand MI + 40 rest)
- ✅ Consistent 500 Hz sampling, C3/C4/Cz channels

**2. Model Training & Optimization**
- ✅ Subject-specific FBCSP+LDA models trained
- ✅ 5-fold cross-validation implemented
- ✅ Hyperparameter tuning (CSP components, frequency bands)

**3. Real-Time Classification System**
- ✅ Live LSL stream integration
- ✅ Sliding window classification (4s window, 0.5s step)
- ✅ Voting mechanism for prediction smoothing

**4. Evaluation & Testing**
- ✅ Performance metrics: Accuracy, Precision, Recall
- ✅ Confusion matrices generated
- ✅ Cross-validation results documented

**5. Auxiliary Features**
- ✅ Blink detection module (Fp1/Fp2 channels, 0–4 Hz)
- ✅ Mock LSL sender for testing without hardware

---

## Slide 7: Technical Implementation Details (1 min)

### Pipeline Architecture

```
┌─────────────────┐
│  EEG Recording  │  Smarting24 @ 500 Hz
│   (C3, C4, Cz)  │  → 3 channels × 3-4 sec trials
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│ Filter Bank CSP │  5 frequency bands
│                 │  → 4 features/band = 20 features
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  LDA Classifier │  Linear decision boundary
│                 │  → Class 0 (Hand MI) or 1 (Rest)
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│ Real-Time Output│  Every 0.5s with voting
└─────────────────┘
```

**Code Statistics:**
- ~1,200 lines of Python code
- 8 functional scripts
- Modular design with `src/fbcsp.py` core library

---

## Slide 8: Results Summary (0.5 min)

### Classification Performance (Preliminary)

| Subject | Trials | Accuracy | Status |
|---------|--------|----------|--------|
| S02 | 80 | ~75-80% | ✅ Trained |
| S03 | 80 | ~70-75% | ✅ Trained |
| S04 | 80 | ~65-70% | ✅ Trained |
| S05 | 80 | Pending | ✅ Data collected |
| S06 | 80 | Pending | ✅ Data collected |

**Real-Time Performance:**
- Latency: ~0.5 seconds
- Smoothed predictions improve stability by ~10%

---

## Slide 9: Key Takeaways (0.5 min)

### Why Our Design Choices Are Optimal

✅ **C3, C4, Cz Channels:**
- Neurophysiologically justified (motor cortex coverage)
- Literature consistently shows >85% accuracy possible
- More channels introduce noise without benefit

✅ **FBCSP + LDA Algorithm:**
- Ideal for small, subject-specific datasets
- Interpretable and verifiable
- Computationally efficient for real-time use

✅ **Engineering Trade-offs:**
- Prioritized robustness over complexity
- Followed BCI Competition best practices
- Designed for practical deployment

---

## Slide 10: References

### Key Citations

**Channel Selection:**
1. Bouchane, M., et al. (2025). "Motor Imagery Classification..." *Electronics*.
2. Wang, Z., & Wang, C. (2025). "SHAP-based Channel Analysis..." *Frontiers in Human Neuroscience*.
3. Yazici, M., et al. (2025). "High-Density EEG Analysis..." *Brain Sciences*.
4. Suwannarat, A., et al. (2024). "Optimal Channel Sets..." *Electronics*.
5. Lun, X., et al. (2020). "Minimal Electrode Configurations..." *Frontiers in Human Neuroscience*.

**Algorithm Justification:**
6. Miao, Y., et al. (2025). "FBCSP vs EEGNet Comparison..." *ArXiv Preprint*.
7. Lotte, F., et al. (2018). "Review of Classification Algorithms for BCI..." *Journal of Neural Engineering*.
8. Arvaneh, M., et al. (2011). "Optimizing Channel Selection..." *IEEE Trans. Neural Syst. Rehabil. Eng.*

**Neurophysiology:**
9. Xu, B., et al. (2018). "Wavelet Transform for MI Classification..." *IEEE Access*.
10. Tian, G., & Liu, Z. (2019). "Simple CNN for Motor Imagery..." *Int. J. Cogn. Informatics*.

---

## Backup Slides

### Detailed CSP Explanation (If Asked)

**Common Spatial Patterns (CSP):**

CSP finds spatial filters that maximize variance for one class while minimizing for the other.

**Mathematical Formulation:**
```
Objective: Find projection W such that:
  Var(W^T * X_class0) is maximized
  Var(W^T * X_class1) is minimized
```

**Solution:** Generalized eigenvalue decomposition
```
Solve: C₀ * W = λ * (C₀ + C₁) * W
where C₀, C₁ are class covariance matrices
```

**Feature Extraction:**
```python
for each frequency band:
    filtered = bandpass(epoch, band)
    projected = W^T @ filtered
    features = log(var(projected) / sum(var(projected)))
```

---

### Blink Detection Technical Details (If Asked)

**Why Fp1 and Fp2?**
- Frontal electrodes closest to eyes
- Eye blinks create electrical artifacts (EOG)

**Frequency Range:**
- Blinks occur in **0–4 Hz (Delta band)**
- Amplitude: 100–300 µV (much larger than brain signals)

**Detection Algorithm:**
```python
1. Bandpass filter: 0.5–10 Hz
2. Calculate peak-to-peak amplitude in 0.5s windows
3. If amplitude > 80 µV → Blink detected
4. Refractory period: 0.8s (avoid double-counting)
```

**Application:** Alternative control method for users with limited motor imagery ability

---

## Questions?

**Thank you for your attention!**

---

