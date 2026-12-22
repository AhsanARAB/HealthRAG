# HealthRAG

**A Retrieval-Augmented Healthcare Knowledge Assistant for trusted, cited answers to consumer health questions, using sentence embeddings, semantic search and an open-source large language model.**
CSL 487 Introduction to Data Science Lab · BS(CS)-6A · Fall 2026 · Instructor: Kubra Bashir
Group: Muhammad Husnain Bin Saeed (leader), Abdul Wasay Rais, Muhammad Ahsan

**Deployed application:** https://healthrag-csl487.streamlit.app

## Problem

People look up symptoms and conditions online, but search engines mix reliable and unreliable pages, general chatbots can give fluent but unsupported answers, and official NIH/CDC content is split across many sites. Given a plain-language health question, HealthRAG returns a short answer grounded in trusted public health documents, shows the source of every answer, and says **"not found in the trusted material"** when the knowledge base does not cover it. It never diagnoses, prescribes or replaces professional care.

## Objectives

1. Knowledge base: about 5,000 MedQuAD answers from nine NIH/CDC collections, cleaned and split into 5,000+ chunks with metadata.
2. Evaluation set of 350 questions: 150 original MedQuAD wording, 150 paraphrased, 50 unanswerable (topics removed from the knowledge base).
3. EDA and K-means topic clustering of the knowledge base.
4. Compare TF-IDF (baseline), dense K-NN (BGE + FAISS) and K-means topic-filtered retrieval with cross-validation.
5. Cited answers from an open-source LLM with a "not found" threshold and a health-safety layer.
6. Evaluate retrieval (Recall@k, MRR), answers (faithfulness, correctness, ROUGE-L, BERTScore), "not found" F1 and response time on held-out questions.
7. Deploy a Streamlit app on a public URL with this repository and README.

Targets: Recall@5 ≥ 0.80, MRR ≥ 0.60, dense ≥ TF-IDF + 10 points Recall@5 on paraphrases, faithfulness ≥ 85%, "not found" F1 ≥ 0.80, under 10 s per answer.

## Dataset

| | MedQuAD | Evaluation set |
|---|---|---|
| Source | [github.com/abachaa/MedQuAD](https://github.com/abachaa/MedQuAD), Ben Abacha and Demner-Fushman, *BMC Bioinformatics* 20:511 (2019) | Built from MedQuAD (`eval/`) |
| Records | 16,407 non-empty QA pairs in the nine collections with answers; 5,154 sampled answers (1,704 topics) in the knowledge base after removing duplicates → 6,782 chunks | 350 questions; 280 development / 70 test, stratified by style |
| Features | question, answer, question type, focus (topic), synonyms, UMLS CUI and semantic type, collection, URL | question, reference answer, gold answer, question type, style |
| Target | none for the knowledge base (searched by similarity); for evaluation, the gold answer of each question | gold answer and reference answer |
| Licence | CC BY 4.0 | — |

Data quality (see `notebooks/01_data_and_eda.ipynb`): 5 empty answers removed, 599 exact duplicate answers, 816 very long answers (IQR rule) split into chunks, 33.6% missing synonyms, strong topic and collection imbalance (GARD and GHR dominate; per-collection quotas in sampling). 50 topics left out of the knowledge base provide the unanswerable questions. Before any experiment, 12 of them turned out to be covered under another name and were replaced (`eval/replace_unanswerable.py`). The paraphrased and unanswerable questions were drafted with AI assistance, as marked in `eval/eval_set_draft.csv`.

## Methodology

```
MedQuAD XML ─► parse ─► clean ─► sample ~5,000 answers (per-collection quotas) ─► overlapping chunks (50 words shared)
question ─► safety checks ─► retriever ─► top-k chunks ─► similarity threshold ("not found")
         ─► LLM answer from the passages only, with numbered citations ─► disclaimer ─► display
   retrievers: TF-IDF + cosine (baseline) | BGE-small embeddings + FAISS K-NN | K-means topic-filtered
```

* **Features:** TF-IDF vectors; 384-dim BGE-small-en-v1.5 sentence embeddings (all-MiniLM-L6-v2 compared); K-means topic labels (k from elbow and silhouette).
* **Tuning:** chunk size 200/300/500, embedding model, clusters and probes, top-k 3/5/8, "not found" threshold; grid search with 5-fold stratified cross-validation on the 280 development questions; the 70 test questions are used once.
* **Generation:** Qwen3-8B (4-bit, non-thinking mode) on Colab for the evaluation; the deployed app uses a hosted model through Groq's free API, because free hosting has no GPU. Closed-book baseline: the same model without passages.
* **Safety layer:** input validation (empty, too long, non-English), urgent-care notice for emergency terms and crisis support notice, refusal of personal diagnosis and medication dosing, disclaimer on every answer, retrieval-only fallback if the model is unavailable.
* **Metrics:** Recall@1/3/5 and MRR by question style; "not found" precision/recall/F1 and confusion matrix; faithfulness and correctness of 50 answers scored by a second model, Phi-4, as judge (RAGAs-style), and reviewed by hand by the group (`results/manual_review_sheet.csv`); ROUGE-L, BERTScore; response time.

## Results

Measured on 70 held-out test questions (60 answerable, 10 unanswerable). The settings were chosen on the 280 development questions only: dense search, 500-word chunks, 8 passages.

| Method | Recall@1 | Recall@5 | MRR | Recall@5, paraphrased questions |
|---|---|---|---|---|
| Dense search (BGE, K-nearest neighbours) | 0.600 | **0.933** | **0.741** | 0.900 |
| K-means topic filter, then dense | 0.600 | 0.900 | 0.727 | 0.867 |
| TF-IDF with cosine similarity (baseline) | 0.233 | 0.650 | 0.405 | 0.533 |

| Target from the proposal | Result | Met |
|---|---|---|
| Recall@5 of at least 0.80 | 0.933 | Yes |
| Dense beats TF-IDF by 10 points on paraphrased questions | 36.7 points | Yes |
| Faithfulness of at least 85% (50 answers scored by a second model) | 92%; manual review of the same answers: 88% | Yes |
| "Not found" F1 of at least 0.80 | 0.720 (0.824 with the rule used in the app) | No |
| Answer in under 10 seconds | 0.9 s in the live app; 8.8 s on average on a Colab T4 | Yes |

Each table is in `results/`, and the report discusses the errors.

## Application

A Streamlit app with three pages:

* **Ask:** chat with a retrieval-method selector and top-k setting. Each answer has numbered citations, links to the official pages and the retrieved passages with their scores.
* **Insights:** collection coverage, question types, chunk lengths, best-covered topics and the K-means topic map.
* **About:** purpose, data, method, limits and the disclaimer.

Sign-in is optional. With an account (email and password, Supabase Auth) chats are saved and can be reopened or deleted. "Continue without an account" gives the full assistant and stores nothing.

![Welcome screen](images/app_home.png)
![A cited answer](images/app_ask.png)
![Insights page](images/app_insights.png)

## Repository

```
app.py                      Streamlit app
src/                        medquad (XML parsing), build_kb, clean, chunk, retrieve, evaluate, generate, pipeline,
                            safety, accounts (Supabase), ui, charts, project
notebooks/00_run_on_colab.ipynb             runs notebooks 02 to 04 on a Colab GPU and saves the results here
notebooks/01_data_and_eda.ipynb             data understanding, cleaning, EDA
notebooks/02_retrieval_experiments.ipynb    embeddings, K-means, cross-validation, test evaluation
notebooks/03_answer_generation_eval.ipynb   Qwen3 answers, baselines, answer metrics
notebooks/04_answer_judging.ipynb           a second model scores 50 answers for faithfulness
data/ eval/ models/ results/ images/        processed data, evaluation set, trained files, tables, charts
dataset/                                    how to download the raw data
report/ report.pdf                          report source, build script and Supabase schema; the final report
tests/                                      tests of cleaning, chunking, retrieval helpers and the safety layer
```

## Setup and running

1. **Data (optional, already in `data/`):** see `dataset/README.md`, then `python -m src.build_kb --medquad dataset/MedQuAD --out data`.
2. **Experiments on Google Colab (T4 GPU):** open `notebooks/00_run_on_colab.ipynb` from GitHub in Colab and run all cells. To save the results back to GitHub, add a Colab secret `GH_TOKEN` (fine-grained token, Contents read and write on this repository only).
3. **Run locally (Python 3.11):** `pip install -r requirements.txt`, then `streamlit run app.py`.
4. **Secrets:** put these in `.streamlit/secrets.toml` (never committed) or in the app's Secrets on Streamlit Cloud:
   ```toml
   GROQ_API_KEY = "..."    # hosted language model; without it the app shows passages only
   SUPABASE_URL = "..."    # accounts and saved chats; without these two the app runs without sign-in
   SUPABASE_KEY = "..."    # publishable (anon) key
   ```
5. **Supabase:** run `report/supabase_schema.sql` once in the project's SQL editor. Row-level security lets each user read only their own chats.
6. **Deploy:** [share.streamlit.io](https://share.streamlit.io) > Create app > this repository, branch `main`, file `app.py`, Python 3.11, and the secrets above.
7. **Tests:** `pip install pytest`, then `pytest tests`.

## Ethics, privacy and limitations

Only public, non-personal health education content is used. Without an account no question is stored. With an account, chats are saved in Supabase, only their owner can read them, and they can be deleted at any time; messages that trigger the crisis notice are never saved. No keys or tokens are in this repository. The app states clearly that it is not medical advice. Limits: English only, US-centric and fixed-date content, and the language model can still make mistakes.

## References

[A] A. Ben Abacha, D. Demner-Fushman, "A question-entailment approach to question answering," *BMC Bioinformatics* 20:511, 2019. [B] MedQuAD, github.com/abachaa/MedQuAD. [1] Y. Gao et al., "Retrieval-augmented generation for large language models: A survey," arXiv:2312.10997. [2] T. A. Dinh et al., "From slides to chatbots," arXiv:2510.22272. [4] A. Yang et al., "Qwen3 technical report," arXiv:2505.09388. [5] S. Xiao et al., "C-Pack," SIGIR 2024. [6] M. Douze et al., "The Faiss library," arXiv:2401.08281. [7] S. Es et al., "RAGAs," EACL 2024. [8] Streamlit docs. [10] SBERT.net. [11] M. Abdin et al., "Phi-4 technical report," arXiv:2412.08905.
