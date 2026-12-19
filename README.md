# HealthRAG

**A Retrieval-Augmented Healthcare Knowledge Assistant for trusted, cited answers to consumer health questions, using sentence embeddings, semantic search and an open-source large language model.**
CSL 487 Introduction to Data Science Lab · BS(CS)-6A · Fall 2026 · Instructor: Kubra Bashir
Group: Muhammad Husnain Bin Saeed (leader), Abdul Wasay Rais, Muhammad Ahsan

**Deployed application:** _URL added after deployment_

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
| Records | 16,407 non-empty QA pairs in the nine collections with answers; 5,154 sampled answers (1,742 topics) in the knowledge base after removing duplicates → 6,782 chunks | 350 questions; 280 development / 70 test, stratified by style |
| Features | question, answer, question type, focus (topic), synonyms, UMLS CUI and semantic type, collection, URL | question, reference answer, gold answer, question type, style |
| Target | none for the knowledge base (searched by similarity); for evaluation, the gold answer of each question | gold answer and reference answer |
| Licence | CC BY 4.0 | — |

Data quality (see `notebooks/01_data_and_eda.ipynb`): 5 empty answers removed, 599 exact duplicate answers, 816 very long answers (IQR rule) split into chunks, 33.6% missing synonyms, strong topic and collection imbalance (GARD and GHR dominate; per-collection quotas in sampling). 50 topics whose names never appear in the knowledge base are held out for unanswerable questions.

## Methodology

```
MedQuAD XML ─► parse ─► clean ─► sample ~5,000 answers (per-collection quotas) ─► 300-word chunks (50 overlap)
question ─► safety checks ─► retriever ─► top-k chunks ─► similarity threshold ("not found")
         ─► LLM answer from the passages only, with numbered citations ─► disclaimer ─► display
   retrievers: TF-IDF + cosine (baseline) | BGE-small embeddings + FAISS K-NN | K-means topic-filtered
```

* **Features:** TF-IDF vectors; 384-dim BGE-small-en-v1.5 sentence embeddings (all-MiniLM-L6-v2 compared); K-means topic labels (k from elbow and silhouette).
* **Tuning:** chunk size 200/300/500, embedding model, clusters and probes, top-k 3/5/8, "not found" threshold; grid search with 5-fold stratified cross-validation on the 280 development questions; the 70 test questions are used once.
* **Generation:** Qwen3-8B (4-bit, non-thinking mode) on Colab for the evaluation; the deployed app uses a hosted model through Groq's free API, because free hosting has no GPU. Closed-book baseline: the same model without passages.
* **Safety layer:** input validation (empty, too long, non-English), urgent-care notice for emergency terms, refusal of personal diagnosis and medication dosing, disclaimer on every answer, retrieval-only fallback if the model is unavailable.
* **Metrics:** Recall@1/3/5 and MRR by question style; "not found" precision/recall/F1 and confusion matrix; faithfulness and correctness of 50 answers scored by an LLM judge (RAGAs-style); ROUGE-L, BERTScore; response time.

## Results

Filled in from `results/` after the Colab runs. No figures are reported before they are measured.

## Application

Streamlit app with three tabs: **Ask** (chat, retrieval-method selector, top-k, cited answer, expandable source passages with links), **Insights** (collection coverage, question types, chunk lengths, best-covered topics, K-means topic map) and **About**. Screenshots in `images/` after deployment.

## Repository

```
app.py                      Streamlit app
src/                        medquad (XML parsing), build_kb, clean, chunk, retrieve, evaluate, generate, pipeline, safety, project
notebooks/01_data_and_eda.ipynb             data understanding, cleaning, EDA
notebooks/02_retrieval_experiments.ipynb    embeddings, K-means, CV tuning, test evaluation (Colab GPU)
notebooks/03_answer_generation_eval.ipynb   Qwen3 answers, baselines, answer metrics (Colab GPU)
data/ eval/ models/ results/ images/ dataset/ (download instructions)
```

## Setup and running

1. **Data (optional, already in `data/`):** see `dataset/README.md`, then `python -m src.build_kb --medquad dataset/MedQuAD --out data`.
2. **Experiments on Google Colab (T4 GPU):** add Colab secrets `GH_TOKEN` (GitHub fine-grained token, Contents read/write on this repo) and `GROQ_API_KEY`. Open notebooks 02 then 03 from GitHub in Colab and run all cells; each pushes its models, results and charts back here.
3. **Run locally:** `pip install -r requirements.txt`, then `streamlit run app.py`. Put `GROQ_API_KEY = "..."` in `.streamlit/secrets.toml` (never committed). Without a key the app runs in retrieval-only mode.
4. **Deploy:** [share.streamlit.io](https://share.streamlit.io) > Create app > this repository, branch `main`, file `app.py`; Advanced settings: Python 3.11, secret `GROQ_API_KEY`.

## Ethics, privacy and limitations

Only public, non-personal health education content is used; user questions are not stored; no keys or tokens are in this repository. Answers are grounded and cited, and the app states clearly that it is not medical advice. Limits: English only, US-centric and fixed-date content, and the language model can still err.

## References

[A] A. Ben Abacha, D. Demner-Fushman, "A question-entailment approach to question answering," *BMC Bioinformatics* 20:511, 2019. [B] MedQuAD, github.com/abachaa/MedQuAD. [1] Y. Gao et al., "Retrieval-augmented generation for large language models: A survey," arXiv:2312.10997. [2] T. A. Dinh et al., "From slides to chatbots," arXiv:2510.22272. [4] A. Yang et al., "Qwen3 technical report," arXiv:2505.09388. [5] S. Xiao et al., "C-Pack," SIGIR 2024. [6] M. Douze et al., "The Faiss library," arXiv:2401.08281. [7] S. Es et al., "RAGAs," EACL 2024. [8] Streamlit docs. [10] SBERT.net.
