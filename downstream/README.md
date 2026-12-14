# Downstream S2S study

Code and outputs for the direct speech-to-speech experiments (Finding 5,
Tables 5 and 6, Appendix A). A frozen mHuBERT encoder feeds a two-pass
UnitY-style model with 35.5M trainable parameters: pass 1 decodes Spanish text,
pass 2 predicts discrete units that a unit vocoder turns into speech. The model
is trained on SonoroNova-ES alone, on SpeechMatrix real pairs, and on mixtures,
with three seeds per arm, and scored with ASR-BLEU on Europarl-ST and FLEURS.

| Step | Script |
|---|---|
| Model, data preparation, training and decoding (shared) | `mhubert_s2ut.py` |
| Eligibility audit of the full pool (the 374 excluded clips) | `full_pool_preflight.py` |
| Train the nested 100 h and full SonoroNova-ES pools | `full_pool_s2st.py` |
| Score the two SonoroNova-ES arms | `final_downstream.py` |
| Fetch and filter SpeechMatrix EN-ES pairs | `speechmatrix_stage.py` |
| Prepare and train the three SpeechMatrix arms | `speechmatrix_followup.py` |
| Score the SpeechMatrix arms | `evaluate_speechmatrix_followup.py` |
| ASR-BLEU, chrF++ and the paired cluster bootstrap | `metrics.py` |
| Paths and speech-unit assets | `config.py`, `data.py` |

Each script takes `--help`.

## Outputs

`results/mhubert_s2ut/<study>/eval/seed{61,62,63}/<arm>/<test>/predictions.tsv.gz`
holds, for every run and test utterance, the reference, the speech cluster
(Europarl-ST speech or FLEURS sentence), the Whisper transcript of the generated
speech, and the first-pass text. `analysis/downstream.py` recomputes every
downstream number in the paper from these files.

| Arm | Paper |
|---|---|
| `scale-100h` | SN 100 h |
| `scale-full` | SN full |
| `real100` | SM 100 h |
| `real100-plus-full` | SM 100 h + SN full |
| `real50-plus-sono50` | SM 50 h + SN 50 h |

References come from the Europarl-ST v1.1 (CC BY-NC 4.0) and FLEURS (CC BY 4.0)
EN-ES test sets.

## Inputs not in this repository

- SonoroNova-ES audio and manifest (Hugging Face).
- Europarl-ST v1.1 (under `~/europarl-st/v1.1/en/es`) and the FLEURS EN-ES
  test set; their prepared manifests go under `data/` (paths at the top of
  `mhubert_s2ut.py`).
- `mhubert_base_vp_en_es_fr_it3.pt`, its layer-11 k-means model (1,000 units),
  and the CSS10 Spanish unit HiFi-GAN vocoder under `models/` (see `config.py`).
- SpeechMatrix clips, fetched by `speechmatrix_stage.py`.

## Environment

Python 3.10, CUDA with BF16, PyTorch and torchaudio 2.8, NumPy 1.26.4,
pandas 2.2.3, SoundFile 0.13.1, PyArrow 21, sacreBLEU 2.6.0, faster-whisper
1.2.1 with CTranslate2 4.7.1, SentencePiece, joblib, scikit-learn, requests, and
fairseq with HuBERT and the Spanish unit vocoder. Transcripts use
`Systran/faster-whisper-large-v3` at revision
`edaa852ec7e145841d8ffdb056a99866b5f0a478`.
