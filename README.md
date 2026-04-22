# Syllable-Based Arabic ASR: Wav2Vec 2.0 vs Whisper 🎙️🔬

A systematic comparison of Wav2Vec 2.0 and Whisper architectures for Arabic syllable-based automatic speech recognition, implemented on a 15-hour Arabic news corpus with a complete pipeline from data preparation to evaluation.

<div align="center">
  <img src="images/thumbnail.png" alt="Syllable-Based Arabic ASR" width="800"/>
</div>

<br>
<div align="center">
  <a href="https://codeload.github.com/TendoPain18/syllable-based-arabic-asr/legacy.zip/main">
    <img src="https://img.shields.io/badge/Download-Files-brightgreen?style=for-the-badge&logo=download&logoColor=white" alt="Download Files" style="height: 50px;"/>
  </a>
</div>

## 📋 Description

This project presents the first systematic, controlled comparison of Wav2Vec 2.0 and Whisper for Arabic syllable-based speech recognition under resource-constrained conditions. The pipeline covers data preparation and syllabification, Wav2Vec 2.0 fine-tuning and evaluation with a 5-gram language model, and Whisper medium fine-tuning and evaluation — all evaluated at both the syllable and sentence level.

## 🎯 Project Objectives

1. Reproduce the syllable-based Wav2Vec 2.0 Arabic ASR system with 5-gram language model integration
2. Fine-tune Whisper Medium on the same dataset under resource-constrained conditions
3. Evaluate both systems at the syllable level (SER) and sentence level (WER, CER)
4. Compare performance across diacritized and undiacritized Arabic text
5. Provide practical guidance on architectural choices for Arabic ASR development

## 📓 Notebooks

| Notebook | Description |
|----------|-------------|
| `arabic_asr_data_prepare_notebook.ipynb` | Downloads the Arabic news corpus, extracts audio, builds the syllabification mapping, and prepares train/test CSV files |
| `arabic_asr_wave2vec_evaluation_organised_notebook.ipynb` | Loads the fine-tuned Wav2Vec 2.0 + 5-gram LM, runs syllable-level and word-level evaluation, and generates comparative visualizations |
| `arabic_asr_whisper_fine_tuning_notebook2.ipynb` | Fine-tunes Whisper Medium on the syllabified Arabic corpus with epoch-based checkpointing and Google Drive integration |
| `arabic_asr_whisper_evaluation_notebook.ipynb` | Evaluates the fine-tuned Whisper model on the test set and computes SER, WER, and CER metrics |

## 🗃️ Dataset

**Arabic News Speech Corpus** — [IbrahimSalah/The_Arabic_News_speech_Corpus_Dataset](https://huggingface.co/datasets/IbrahimSalah/The_Arabic_News_speech_Corpus_Dataset)

| Split | Hours | Utterances |
|-------|-------|------------|
| Training | 12.5 | 8,456 |
| Validation | 1.0 | — |
| Test | 1.5 | 940 |
| **Total** | **15.0** | **9,396** |

- Modern Standard Arabic (MSA), broadcast news domain
- Full diacritics (Tashkeel) included
- 3,181 unique syllables
- Mean utterance duration: 5.86 seconds
- Syllable distribution: CV (42%), CVC (30%), CVV (23%), CVVC (4%), CVCC (<1%)

## 🏗️ System Architecture

```
Raw Audio (WAV, 16 kHz)
        ↓
Rule-Based Syllabification (~97% accuracy)
        ↓
┌───────────────────────┬──────────────────────────┐
│    Wav2Vec 2.0        │       Whisper Medium      │
│  (XLSR-53, SSL)       │  (769M params, Seq2Seq)   │
│  CTC + 5-gram LM      │  Fine-tuned 2 epochs      │
└───────────────────────┴──────────────────────────┘
        ↓
Syllable-Level Evaluation (SER)
        ↓
Syllable → Word Conversion (mT5)
        ↓
Sentence-Level Evaluation (WER, CER)
```

## 📊 Results

### Syllable Error Rate (SER)

| System | With Tashkeel | Without Tashkeel |
|--------|--------------|-----------------|
| Wav2Vec 2.0 (No LM) | 12.26% | 11.04% |
| Wav2Vec 2.0 + 5-gram LM | 6.86% | **6.19%** |
| Whisper Medium (2 epochs) | — | 61.60% |

### Word Error Rate (WER) — Wav2Vec 2.0

| Configuration | WER |
|--------------|-----|
| With Tashkeel + LM | 1.031 |
| Without Tashkeel + LM | **0.672** |

**Key Findings:**
- The 5-gram language model reduces SER by ~44% relative for Wav2Vec 2.0
- Wav2Vec 2.0 achieves nearly **10× lower SER** than Whisper under these conditions
- Whisper's higher SER is attributed to severe computational constraints (2 epochs vs. 30,000–40,000 recommended steps, batch size 8 due to GPU memory crashes)
- Undiacritized evaluation consistently outperforms diacritized, due to reduced vocabulary ambiguity

## 🚀 Getting Started

### Prerequisites

```
Python 3.8+
Google Colab (recommended, GPU required)
Google Drive (for model checkpoints and data)
```

### Dependencies

```bash
pip install transformers datasets jiwer
pip install https://github.com/kpu/kenlm/archive/master.zip
pip install pyctcdecode librosa soundfile tqdm
pip install openai-whisper
```

### Running the Pipeline

Run the notebooks in order:

1. **Data Preparation** — `arabic_asr_data_prepare_notebook.ipynb`
   - Downloads the dataset from Hugging Face (~5.32 GB)
   - Applies rule-based syllabification
   - Outputs `train.csv` and `test.csv` with audio paths and syllable sequences

2. **Wav2Vec 2.0 Evaluation** — `arabic_asr_wave2vec_evaluation_organised_notebook.ipynb`
   - Loads `IbrahimSalah/Syllables_final_Large` from Hugging Face
   - Evaluates with and without 5-gram LM
   - Outputs SER, WER, CER reports and visualizations

3. **Whisper Fine-Tuning** — `arabic_asr_whisper_fine_tuning_notebook2.ipynb`
   - Fine-tunes `openai/whisper-medium` on the syllabified corpus
   - Epoch-based checkpointing to Google Drive
   - Supports resuming from checkpoint

4. **Whisper Evaluation** — `arabic_asr_whisper_evaluation_notebook.ipynb`
   - Evaluates the fine-tuned Whisper checkpoint
   - Computes SER, WER, CER against the test set

## 🙏 Acknowledgments

- Course: Speech Processing — Communications and Information Engineering, Zewail City University of Science and Technology
- Dataset: [IbrahimSalah/The_Arabic_News_speech_Corpus_Dataset](https://huggingface.co/datasets/IbrahimSalah/The_Arabic_News_speech_Corpus_Dataset)
- Pre-trained model: [IbrahimSalah/Syllables_final_Large](https://huggingface.co/IbrahimSalah/Syllables_final_Large)
- Based on: Abdalaal et al., "Syllable-based Arabic speech recognition using Wav2Vec," 2023

<br>
<div align="center">
  <a href="https://codeload.github.com/TendoPain18/syllable-based-arabic-asr/legacy.zip/main">
    <img src="https://img.shields.io/badge/Download-Files-brightgreen?style=for-the-badge&logo=download&logoColor=white" alt="Download Files" style="height: 50px;"/>
  </a>
</div>

## <!-- CONTACT -->
<div id="toc" align="center">
  <ul style="list-style: none">
    <summary>
      <h2 align="center">
        🚀
        CONTACT ME
        🚀
      </h2>
    </summary>
  </ul>
</div>
<table align="center" style="width: 100%; max-width: 600px;">
<tr>
  <td style="width: 20%; text-align: center;">
    <a href="https://www.linkedin.com/in/amr-ashraf-86457134a/" target="_blank">
      <img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" style="height: 33px; width: 120px;"/>
    </a>
  </td>
  <td style="width: 20%; text-align: center;">
    <a href="https://github.com/TendoPain18" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white" style="height: 33px; width: 120px;"/>
    </a>
  </td>
  <td style="width: 20%; text-align: center;">
    <a href="mailto:amrgadalla01@gmail.com">
      <img src="https://img.shields.io/badge/Gmail-D14836?style=for-the-badge&logo=gmail&logoColor=white" style="height: 33px; width: 120px;"/>
    </a>
  </td>
  <td style="width: 20%; text-align: center;">
    <a href="https://www.facebook.com/amr.ashraf.7311/" target="_blank">
      <img src="https://img.shields.io/badge/Facebook-1877F2?style=for-the-badge&logo=facebook&logoColor=white" style="height: 33px; width: 120px;"/>
    </a>
  </td>
  <td style="width: 20%; text-align: center;">
    <a href="https://wa.me/201019702121" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-25D366?style=for-the-badge&logo=whatsapp&logoColor=white" style="height: 33px; width: 120px;"/>
    </a>
  </td>
</tr>
</table>
<!-- END CONTACT -->

## **Pushing the boundaries of Arabic speech recognition through syllable-based modeling! 🎙️✨**
