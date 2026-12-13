# Smart Box — NLP Email Assistant

A Gradio application that applies five NLP models to an incoming email: it classifies the email's category, scores its sentiment, extracts named entities and dates, summarises long messages, and drafts a reply. Built as an MSc capstone project.

![Smart Box interface](https://github.com/user-attachments/assets/03ef6b55-2ae4-401d-bc54-e1ba978a472c)

## Problem

Staff in a busy organisation spend a large share of their day triaging email. Smart Box tests how far off-the-shelf and fine-tuned language models can automate the first pass: route the message, flag its tone, pull out the key facts and propose a reply for a human to edit.

## Pipeline

| Tab | Task | Model | Code |
| --- | --- | --- | --- |
| Category | 5-class classification: Urgent Requests, Project Updates, Client Communications, Meeting Coordination, Internal Announcements | `roberta-base` fine-tuned (this repo) | `app.py` |
| Sentiment | 3-class: Positive, Neutral, Negative | `roberta-base` fine-tuned (this repo) | `app.py` |
| NER | People, organisations, locations, dates | spaCy `en_core_web_sm` + `dbmdz/bert-large-cased-finetuned-conll03-english`; regex date parser | `key_info.py` |
| Summary | Abstractive summary for emails over 50 words | `facebook/bart-large-cnn` | `summarization_with_bart.py` |
| Response Generator | Professional reply draft | Llama-2-7B-Chat, 2-bit GGUF quantisation, via `llama-cpp-python` | `app.py`, `llama2_response_mail_generator.py` |

Each tab returns the model's label and confidence (classification) or text (summary, reply).

## Repository structure

```
app.py                                         Gradio app: loads all models, defines the five tabs
key_info.py                                    Entity and date extraction
summarization_with_bart.py                     Length-aware summarisation
llama2_response_mail_generator.py              Stand-alone reply generator
fine_tuned_roberta_for_category_model_/        Fine-tuned category classifier (weights in Git LFS)
fine_tuned_roberta_for_sentiment_analysis_2000_/  Fine-tuned sentiment classifier (weights in Git LFS)
requirements.txt                               Python dependencies
Dockerfile                                     Container build
```

## How to run

The fine-tuned weights are stored with [Git LFS](https://git-lfs.com), so install it before cloning:

```bash
git lfs install
git clone https://github.com/imen-ayadi/Smart-Box.git
cd Smart-Box
pip install -r requirements.txt
python app.py
```

The app opens at `http://127.0.0.1:7860`. On first start it downloads BART, the BERT NER model and the Llama-2 GGUF file (about 2.8 GB) from Hugging Face, so the first launch takes several minutes. A CPU is enough; a GPU speeds up the RoBERTa models.

With Docker:

```bash
docker build -t smart-box .
docker run -p 7860:7860 smart-box
```

## Limitations

- The training emails for the two fine-tuned classifiers are not included in this repository, so the fine-tuning itself cannot be reproduced from here.
- The 2-bit Llama-2 model trades reply quality for memory; replies need human review.
- English only.

## Possible extensions

- Multilingual support (for example XLM-RoBERTa).
- Connectors for Gmail or Outlook to process a live inbox.
- An evaluation notebook reporting accuracy and F1 for both classifiers on a held-out set.

## Tools

Python, Hugging Face Transformers, PyTorch, spaCy, llama-cpp-python, Gradio, Docker.
