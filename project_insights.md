# Project Insights — Scam Message Detector (Pure NumPy/pandas)

## 1. Executive Summary

This project builds an end-to-end **Scam Message Detector** in Streamlit using `spam.csv`, with **100% pure NumPy/pandas modelling** (zero `scikit-learn`, `SciPy`, `TensorFlow`, or `PyTorch`). A custom unigram + bigram TF-IDF vectorizer with semantic scam markers feeds a **2-hidden-layer Neural Network** trained with Adam, Dropout, L2 weight decay, and early stopping.

On the held-out, deduplicated test set (**775 unseen messages**, 97 spam / 678 ham), the 2-layer NN substantially outperforms both the majority-class baseline and a tuned Multinomial Naive Bayes baseline:

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / FN / TN |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline (always ham) | 0.50 | 0.8748 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1252 | 0 / 0 / 97 / 678 |
| Multinomial NB (`alpha=1.0`) | 0.50 | 0.9819 | 0.9462 | 0.9072 | 0.9263 | 0.9537 | 0.9318 | 88 / 5 / 9 / 673 |
| **2-Layer NN (default)** | **0.50** | **0.9871** | **0.9888** | **0.9072** | **0.9462** | **0.9839** | **0.9622** | **88 / 1 / 9 / 677** |
| 2-Layer NN (val-tuned) | 0.36 | 0.9845 | 0.9670 | 0.9072 | 0.9362 | 0.9839 | 0.9622 | 88 / 3 / 9 / 675 |

---

## 2. Data Forensics & Cleaning Findings (`spam.csv`)

Inspecting `spam.csv` (503,663 bytes) before modelling surfaced several important issues that naive loading would miss:

1. **Non-UTF-8 Encoding:** Strict `utf-8` and `utf-8-sig` decoding fail at byte offset `606` (`invalid continuation byte`). `latin-1` (and `cp1252`) decode cleanly.
2. **Overflow Columns (`Unnamed: 2`, `Unnamed: 3`, `Unnamed: 4`):** Unescaped commas spilled message content across columns in **50 rows** (`Unnamed: 2`: 50, `Unnamed: 3`: 12, `Unnamed: 4`: 6). Reconstructing them with `", "` preserves the complete text rather than silently truncating 50 messages.
3. **Mojibake & HTML Entities:** **258 rows** contained double-encoded `å£` (repaired to `£`), smart-quote mojibake (`åÕ`, `\x89Û÷`, `\x89Ûª`, `\x89ÛÒ`) was normalized, and **309 rows** contained HTML entities (`&amp;`, `&lt;`, `&gt;`, `&quot;`) which were unescaped.
4. **Hidden Trailing-Space & Case Duplicates:** Naive `drop_duplicates(subset=["v1", "v2"])` removes `403` rows. Normalizing whitespace and casing caught **12 additional duplicates** (11 trailing-whitespace *spam* duplicates + 1 case-only *ham* duplicate), removing **415 total duplicates** (`5,572 → 5,157` unique messages: **4,515 ham**, **642 spam** = **12.45% spam**). Leaving duplicates across train/test splits would artificially inflate metrics.
5. **Length Asymmetry:** Spam messages are nearly **2× longer** than ham messages on average (**137.5 chars / 23.7 words** vs. **70.5 chars / 14.2 words**).
6. **Zero Label Conflicts:** No normalized message text appears with both `ham` and `spam` labels.

---

## 3. Modelling Design & Leakage Prevention

- **Stratified Split:** Pure-NumPy 70% train (**3,609**), 15% validation (**773**), 15% test (**775**), preserving ~12.45% spam ratio in every split (`seed=42`).
- **Train-Only Fitting:** Both the TF-IDF vocabulary (**4,000** unigrams + bigrams, `min_df=2`, sublinear TF, smooth IDF, L2 normalization) and the Multinomial Naive Bayes parameters are fit **exclusively on `X_train`**. Validation and test texts are only transformed.
- **Semantic Scam Markers:** Regex normalization maps URLs, emails, currency amounts, phone numbers, shortcodes, multi-exclamation bursts, and numbers into canonical tokens (`[URL]`, `[MONEY]`, `[PHONE]`, `[SHORTCODE]`, `[EMAIL]`, `[MULTI_!]`, `[NUMBER]`) before tokenization. This helps the model generalize to unseen phone numbers and amounts (e.g., new phishing links or prize values).
- **2-Hidden-Layer Neural Network:**
  - `Input(4000) → Dense(128, ReLU, Dropout 0.35) → Dense(64, ReLU, Dropout 0.25) → Dense(1, Sigmoid)`
  - **520,449** trainable parameters, He initialization for ReLU layers, Xavier for output.
  - Adam optimizer (`lr=0.0007`), L2 weight decay (`0.0004`), mini-batch size `64`, early stopping (`patience=7`) on validation binary cross-entropy.
  - Converged smoothly to **best epoch 5** (`val_loss = 0.0449`), stopping at epoch 12. Total training time: **5.41 seconds**.
- **Tie-Safe ROC/PR Curves:** Boundary-aware curve construction guarantees constant baselines report exact theoretical values (`ROC-AUC = 0.5000`, `PR-AUC = 0.1252` = spam prevalence).

---

## 4. Key Analytical Insights

1. **Why Accuracy Alone Misleads:** Always predicting `ham` achieves **87.48% accuracy** while catching **0 out of 97 spam messages** (`precision = 0.0000`, `recall = 0.0000`, `F1 = 0.0000`). Precision, recall, F1, and PR-AUC are essential under class imbalance.
2. **Neural Net Beats Naive Bayes on Precision & Ranking:** At the same `90.72%` recall (`88/97` spam caught), the 2-layer NN cuts false positives by **80%** compared with Multinomial NB (**1 FP vs. 5 FP**, precision `0.9888` vs. `0.9462`) and lifts **ROC-AUC** (`0.9839` vs. `0.9537`) and **PR-AUC** (`0.9622` vs. `0.9318`).
3. **Small-Validation-Set Threshold Variance:** Tuning the threshold on the 96-spam validation split picked `t = 0.36` (val F1 `0.9519` vs. `0.9514` at `0.50`). On the held-out test set, `0.36` introduced **2 extra false positives** (`F1 = 0.9362` vs. `0.9462` at `0.50`). Both results are reported honestly; the app defaults to `0.50` while letting users interactively explore precision/recall trade-offs.
4. **Top Predictive Signals:**
   - **Spam-pushing:** `call [PHONE]`, `[PHONE]`, `claim`, `prize`, `tone`, `guaranteed`, `[MONEY]`, `[SHORTCODE]`, `your mobile`, `pobox`.
   - **Ham-pushing:** `lor`, `come`, `happy`, `much`, `wat`, `later`, `way`, `ask`, `home`, `cos`, `morning`, `lol`.
5. **Real Test-Set Error Analysis:**
   - **False positives** (e.g., `"Hey pple...$700 or $900 for 5 nights..."` and `"It's ... only $140 ... ($900)"` at `t=0.36`) share currency markers with prize scams despite being normal housing/travel chats.
   - **False negatives** fall into two groups: (a) subtle adult/trivia/website promo spam lacking classic `£` / `0906` / `claim` keywords (e.g., `www.areyouunique.co.uk`, `PICSFREE1`), and (b) **noisy/mislabeled rows** in the original dataset (e.g., a harmless parenting joke and a user casually asking about receiving dating spam).

---

## 5. Security, Privacy & Gemini Integration

- **Environment-Based Secrets:** `GEMINI_API_KEY` is read solely from `os.environ` (with optional untracked `.env` support). No keys are hardcoded, logged, or committed (`.gitignore` excludes `.env`).
- **Prompt-Injection Defense:** User messages passed to Gemini are wrapped in `<UNTRUSTED_MESSAGE>` / `<UNTRUSTED_BATCH>` delimiters with explicit instructions to treat them as inert data and ignore embedded commands.
- **XSS Protection:** Message text rendered inside custom HTML cards in Streamlit is escaped via `html.escape()`.
- **Offline Fallback:** When `GEMINI_API_KEY` is absent or the API call fails, the app gracefully displays a clearly labeled offline heuristic explanation and safety checklist.
- **Windows Security Preserved:** All Windows security protections remain enabled; Streamlit runs with CORS and XSRF protection active.

---

## 6. Limitations & Next Steps

- **Dataset Vintage & Geographic Bias:** The public SMS Spam Collection skews toward older UK SMS spam (`0906` numbers, ringtones, `£` prizes). Modern smishing (QR codes, spoofed delivery URLs, WhatsApp/Telegram investment scams, AI-polished phishing) requires fresher, geographically diverse data.
- **Possible Improvements:**
  - Add character n-grams (e.g., 3–5 chars) to catch obfuscated words like `FR3E`, `C@SH`, or `PICSFREE1`.
  - Evaluate k-fold stratified cross-validation so threshold selection has much lower variance than a single 96-spam validation split.
  - Perform a systematic label-noise audit on the public dataset (with caution not to alter the test benchmark unfairly).
  - Add sender metadata or domain-reputation checks in production deployments.
