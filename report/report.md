---
title: "HealthRAG: A Healthcare Knowledge Assistant"
subtitle: "Trusted, Cited Answers to Consumer Health Questions using Sentence Embeddings, Semantic Search and an Open-Source Large Language Model"
author:
  - "Muhammad Husnain Bin Saeed (02-134241-012, Group Leader)"
  - "Abdul Wasay Rais (02-134241-067)"
  - "Muhammad Ahsan (02-134241-101)"
date: "CSL 487 Introduction to Data Science Lab · BS(CS)-6A · Fall 2026 · Instructor: Kubra Bashir"
---

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Abstract

People look up symptoms and treatments online, but search engines mix reliable and unreliable pages, and general chatbots can give confident answers without a source. HealthRAG is a web application that answers plain-language health questions only from trusted NIH and CDC material, links the source of every answer, and says "not found in the trusted material" when the material does not cover a question. The knowledge base holds 5,154 answers on 1,704 topics, sampled from nine collections of the public MedQuAD dataset. We compared three retrieval methods: TF-IDF with cosine similarity (baseline), dense K-nearest-neighbour search over BGE sentence embeddings, and K-means topic-filtered search. Settings were chosen on 280 development questions with 5-fold cross-validation, and the final results come from 70 held-out questions. Dense search was best: the passage that answers the question was among the first five results for 93.3% of the test questions, against 65.0% for TF-IDF, and the gap was 36.7 points on questions written in everyday words. A second language model judged 92% of 50 generated answers to be fully supported by the retrieved passages. Detecting questions that the material does not cover remains the weakest part, with an F1 of 0.720 against a target of 0.80. The application is deployed on Streamlit Community Cloud.

# 1. Introduction and Background

Many people now read about symptoms, conditions, tests and treatments online before, or instead of, speaking to a clinician. Reliable information exists: the U.S. National Institutes of Health (NIH), the CDC and MedlinePlus publish reviewed explanations of hundreds of diseases. But it is spread over many websites, written in different styles, and hard to search for someone who does not know the medical term for what they are experiencing.

General chatbots explain health topics fluently, but they can produce wrong or unsupported answers and rarely show where an answer came from. In healthcare that can be harmful. This project applies Data Science to a practical question: can trusted public health content be turned into a searchable assistant that answers in plain language, cites its sources and admits when it does not know?

The approach is Retrieval-Augmented Generation (RAG) [1]. Health documents are cleaned and converted to vectors, the passages closest in meaning to a question are retrieved, and an open-source language model writes a short answer using only those passages.

# 2. Problem Statement and Objectives

**How people handle this today.** Search engines match keywords and leave the user to judge many results. Chatbots give fluent answers with no verifiable source. Official health websites are reliable, but the user must know where to look and which term to use. Keyword search inside a site fails when the question is worded differently from the page: "why do I feel thirsty all the time?" does not match a page titled "Diabetes Insipidus".

**Problem statement.** Given a plain-language health question from a member of the public, return a short, understandable answer that is grounded in trusted public health documents, show the source of every answer, and clearly say "not found in the trusted material" when the knowledge base does not contain the answer. The system must never diagnose, prescribe or replace professional care.

**Target users.** The general public, patients and caregivers; nursing and health-science students; and community health educators who need talking points they can verify.

**Objectives (from the proposal).**

1. Build a knowledge base of about 5,000 MedQuAD answers from nine collections, giving at least 5,000 text chunks with metadata.
2. Build an evaluation set of 350 questions: 150 in the original wording, 150 paraphrased and 50 unanswerable.
3. Analyse the data with EDA and K-means topic clustering.
4. Compare TF-IDF, dense K-NN and K-means filtered retrieval, and select the best on cross-validated development data.
5. Generate cited, safe answers with a "not found" response and a health-safety layer.
6. Evaluate retrieval, answers, "not found" decisions and response time on held-out questions.
7. Deploy a Streamlit application on a public URL with a documented GitHub repository.

**Why Data Science and Machine Learning.** Matching a layperson's wording to the right medical passage depends on meaning, not exact words. Sentence embeddings place related texts close together, which keyword rules and fixed FAQs cannot do. RAG is preferred to training a language model because it needs no costly training, can be updated by adding documents and can cite its sources. The TF-IDF baseline is kept so that the benefit of each component is measured, not assumed.

# 3. Literature Review and Existing Solutions

Ben Abacha and Demner-Fushman [A] built MedQuAD and showed that answering consumer health questions by matching them to already answered questions from trusted sources is effective, which is the idea this project extends with passage retrieval and generated answers. Gao et al. [1] survey RAG systems and describe the retrieve-then-generate design used here, and how grounding reduces hallucination. Dinh et al. [2] apply RAG to university course materials and compare it with a model answering alone, which motivates our closed-book baseline. For retrieval we use BGE-small-en-v1.5 from the C-Pack family [5] and compare it with all-MiniLM-L6-v2 [10]; FAISS [6] performs the nearest-neighbour search. For generation we use Qwen3 [4], an open model family. RAGAs [7] defines faithfulness as the share of claims in an answer that the retrieved text supports, which we follow.

| Existing solution | Strength | Limitation that HealthRAG addresses |
|---|---|---|
| Web search engines | Very wide coverage | Mix reliable and unreliable pages; keyword matching |
| General chatbots | Fluent, plain language | May invent facts; often no verifiable source |
| MedlinePlus, CDC and other official sites | Reviewed, reliable content | Spread over many sites; the user must know the right term |
| **HealthRAG** | Plain answers from official pages only, each with a link | Limited to its knowledge base, and says so when a topic is missing |

# 4. Dataset Description and Source

**MedQuAD** [A, B] is a public collection of 47,457 question-answer pairs from 12 NIH websites, covering 37 question types, published under the CC BY 4.0 licence. The dataset's authors removed the answers of three MedlinePlus collections (A.D.A.M., Drugs, and Herbs and Supplements) for copyright reasons, so we use the nine collections that contain answers.

| | MedQuAD, nine collections | Knowledge base (sample) | Evaluation set |
|---|---|---|---|
| Records | 16,407 question-answer pairs | 5,154 answers, 1,704 topics, 6,782 chunks of up to 300 words | 350 questions |
| Collection method | XML files downloaded from GitHub (commit 577bd37) and parsed with Python | Whole topics sampled per collection, at least 250 pairs from each where available | Built from MedQuAD questions and answers |
| Target variable | None (unlabelled text, searched by similarity) | None | The gold answer of each question |

**Features.** Question, answer, question type, focus (the disease or topic), synonyms, UMLS concept identifier, semantic type, source collection and source URL. The project adds `chunk_text`, `chunk_length` and `topic_cluster` (the K-means topic).

**Why this dataset.** Its answers come from reviewed public health pages, every answer has a source URL that can be cited, and its questions are typical of what consumers ask.

**Evaluation set.** 150 questions keep the MedQuAD wording, 150 are paraphrased into everyday wording, and 50 ask about topics left out of the knowledge base. The paraphrased and unanswerable questions were drafted with AI assistance; the file `eval/eval_set_draft.csv` marks who wrote each question and who reviewed it. The group reviewed the 200 drafted questions and seven of the original ones, 69 per member and also with AI-written helper notes, and marked 21 as having a problem (Section 14). Before any experiment was run, a check of the 50 unanswerable questions found 12 whose topic the knowledge base covers under another name (for example, "Hepatocellular carcinoma, childhood" is covered by "Childhood Liver Cancer"). They were replaced by topics that a keyword search does not find in the knowledge base (`eval/replace_unanswerable.py`). When MedQuAD answers the same question on more than one page, any of those answers counts as correct.

**Limitations.** The content is US-centric and a fixed snapshot, some topics have far more pairs than others, it is English only, and it is general education, not patient data.

# 5. Methodology and Workflow

![Figure 1. How HealthRAG works](../images/08_workflow.png){width=85%}

| Stage | What was done | Output |
|---|---|---|
| 1. Problem understanding | Scope, users, safety rules and success criteria | Section 2 |
| 2. Data collection | Download and parse MedQuAD; build the evaluation set | `data/`, `eval/` |
| 3. Data understanding | Types, missing values, duplicates, distributions | Notebook 01 |
| 4. Cleaning | Markup, whitespace, empties, duplicates, long answers | `src/clean.py`, `src/build_kb.py` |
| 5. EDA | Coverage, question types, lengths, imbalance, terms | Notebook 01, Section 7 |
| 6. Feature engineering | TF-IDF, sentence embeddings, topic labels | Notebook 02, Section 8 |
| 7. Modelling | Three retrievers, tuning, answer generation | Notebooks 02 to 04 |
| 8. Evaluation | Retrieval, "not found", answer quality, speed | Section 10 |
| 9 and 10. Application and deployment | Streamlit app on a public URL | Sections 11 and 12 |

The embeddings, the tuning and the language model ran on Google Colab with a T4 GPU. Every notebook is stored in the repository with its outputs, and the numbers in this report are read from the files those runs saved in `results/`.

# 6. Data Preprocessing and Cleaning

| Issue found | Extent | Treatment |
|---|---|---|
| Empty answers | 5 pairs | Dropped |
| Exact duplicate answers | 599 in the nine collections | Duplicates inside the sample removed, found by comparing a lower-case, letters-and-digits version of the text |
| Very long answers (IQR rule, over 524 words) | 816 answers, up to 4,281 words | Kept and split into chunks |
| Markup and HTML entities | 1 answer | Decoded and stripped |
| Inconsistent whitespace, bullets and Unicode | Throughout | Normalised (NFKC), bullets unified, blank lines squeezed |
| Missing synonyms / UMLS concept | 33.6% / 3.4% | Kept; the fields are not used for retrieval |

**Sampling.** Whole topics were sampled per collection until each collection reached its quota (in proportion to its size, but at least 250 pairs where available), so that small collections such as CDC are represented and no topic is half included. After removing duplicates 5,154 answers remained.

**Chunking.** Answers were split into overlapping chunks (50 words shared), with the topic name placed in front of each chunk so that a passage from the middle of a long answer still says what it is about. Sizes of 200, 300 and 500 words were built for tuning.

# 7. Exploratory Data Analysis

**Coverage.** Two genetic and rare-disease sites, GHR (5,430 pairs) and GARD (5,389), hold 66% of the pairs, while CDC has 270. The quotas raise the share of the smaller sites, which cover the common conditions most users ask about.

![Figure 2. Pairs per collection: all of MedQuAD and the knowledge-base sample](../images/01_source_coverage.png){width=85%}

**Question types.** The knowledge base has 15 question types, and three of them (information, symptoms and treatment) make up 60% of the pairs. Questions about complications or stages are rare, so the assistant is weaker there.

![Figure 3. Question types in the knowledge base](../images/02_question_types.png){width=85%}

**Lengths.** The median answer has 144 words, but the longest has 4,281. About 82% of the answers fit in a single 300-word chunk; the peak at the right of the chunk histogram is the full-size chunks of long answers. National Cancer Institute and NHLBI answers are the longest.

![Figure 4. Answer and chunk lengths](../images/03_lengths.png){width=85%}

![Figure 5. Answer length by collection](../images/04_length_by_collection.png){width=85%}

**Topic imbalance.** Of 1,704 topics, 767 have only one question-answer pair, while Alzheimer's disease has 25 and colorectal cancer 22. A question about a well-covered topic therefore has many similar passages competing for the top places.

![Figure 6. Question-answer pairs per topic](../images/05_topic_imbalance.png){width=85%}

![Figure 7. Most frequent terms](../images/06_top_terms.png){width=85%}

![Figure 8. Evaluation questions by style and split](../images/07_eval_set.png){width=85%}

**What the EDA changed.** The skewed coverage led to per-collection quotas, the long answers led to chunking with overlap, and the many near-identical rare-disease pages explain why the topic name is kept in every chunk.

# 8. Feature Engineering

* **TF-IDF.** Unigrams and bigrams without English stop words, with sublinear term frequency; texts are compared by cosine similarity.
* **Sentence embeddings.** BGE-small-en-v1.5 (384 dimensions) with its recommended query prefix, and all-MiniLM-L6-v2 as a lighter alternative. Vectors are normalised, so the inner product equals cosine similarity.
* **Topic labels.** K-means clusters of the embeddings, named by their most typical words.
* **Chunk size** and **embedding model** are treated as feature choices and selected by cross-validation.

# 9. Model Development

* **Method 1, TF-IDF + cosine (baseline).** Rank all chunks by similarity to the question's TF-IDF vector.
* **Method 2, dense K-NN.** Exact nearest-neighbour search with FAISS over the embeddings.
* **Method 3, K-means filtered.** Compare the question with the cluster centres and search only the chunks of the nearest clusters.
* **"Not found".** If the best passage scores below a threshold, the answer is "not found" and the language model is not called. Above the threshold the model can still reply "not found" when the passages do not contain the answer.
* **Answer generation.** Qwen3-8B (4-bit, non-thinking mode) receives the question and the top passages, may use only those passages, and must cite them by number in at most six sentences.

**Tuning protocol.** The 350 questions were split 280/70, stratified by style. On the development questions, a grid of chunk sizes, embedding models, cluster counts and clusters searched was scored with stratified 5-fold cross-validation [3]: in each fold the best setting on four folds was scored on the fifth. Top-k and the thresholds were then set on the development questions. The 70 test questions were used once, after every choice was fixed.

**Selected settings.** Dense K-NN (FAISS) with bge-small-en-v1.5, 500-word chunks and top-k 8. K-means uses 10 clusters and searches the nearest 3. "Not found" thresholds: TF-IDF + cosine 0.168, Dense K-NN (FAISS) 0.736, K-means filtered 0.737.

![Figure 9. Choosing the number of K-means clusters (300-word chunks)](../images/10_kmeans_elbow_silhouette.png){width=85%}

The silhouette score is low everywhere and peaks at about 0.10 with 30 clusters, and the inertia curve has no sharp elbow. Health topics overlap, so the passages do not form clearly separated groups. The number of clusters was therefore chosen by retrieval quality: of 10, 20 and 40 clusters, 10 with the nearest 3 searched worked best.

**Table 1. Ten best settings and the best TF-IDF and K-means settings on the 240 answerable development questions**

| Method | Chunk size | Model | Clusters | Searched | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|---|---|---|---|
| Dense K-NN (FAISS) | 500 | BGE-small |  |  | 0.646 | 0.871 | 0.925 | 0.766 |
| Dense K-NN (FAISS) | 300 | BGE-small |  |  | 0.658 | 0.858 | 0.917 | 0.769 |
| Dense K-NN (FAISS) | 200 | BGE-small |  |  | 0.642 | 0.850 | 0.917 | 0.756 |
| K-means filtered | 300 | BGE-small | 10 | 3 | 0.617 | 0.812 | 0.875 | 0.726 |
| Dense K-NN (FAISS) | 300 | MiniLM |  |  | 0.592 | 0.792 | 0.871 | 0.704 |
| K-means filtered | 500 | BGE-small | 10 | 3 | 0.600 | 0.812 | 0.858 | 0.710 |
| K-means filtered | 200 | BGE-small | 10 | 3 | 0.604 | 0.792 | 0.854 | 0.709 |
| K-means filtered | 300 | BGE-small | 20 | 3 | 0.642 | 0.808 | 0.838 | 0.731 |
| K-means filtered | 500 | BGE-small | 20 | 3 | 0.608 | 0.792 | 0.829 | 0.709 |
| K-means filtered | 200 | BGE-small | 20 | 3 | 0.592 | 0.775 | 0.829 | 0.693 |
| TF-IDF + cosine | 500 |  |  |  | 0.325 | 0.537 | 0.713 | 0.470 |


**Table 2. 5-fold cross-validation of the model selection**

| Fold | Chosen method | Chunk size | Model | Recall@5 on 4 folds | Recall@5 on held-out fold | MRR on held-out fold |
|---|---|---|---|---|---|---|
| 1 | Dense K-NN (FAISS) | 500 | BGE-small | 0.932 | 0.896 | 0.749 |
| 2 | Dense K-NN (FAISS) | 500 | BGE-small | 0.922 | 0.938 | 0.793 |
| 3 | Dense K-NN (FAISS) | 500 | BGE-small | 0.917 | 0.958 | 0.796 |
| 4 | Dense K-NN (FAISS) | 500 | BGE-small | 0.943 | 0.854 | 0.759 |
| 5 | Dense K-NN (FAISS) | 500 | BGE-small | 0.911 | 0.979 | 0.732 |


All five folds chose the same setting: dense search, BGE-small and 500-word chunks. Its Recall@5 on the held-out folds averaged 0.925 (from 0.854 to 0.979) and its MRR 0.766. Chunk size mattered little for dense search (0.917 to 0.925 on all development questions). The embedding model mattered more: with 300-word chunks BGE-small reached 0.917 and MiniLM 0.871. K-means filtering lost some correct passages, because the right passage is sometimes in a cluster that was not searched.

![Figure 10. Recall at different numbers of retrieved passages, development questions](../images/11_recall_at_k.png){width=85%}

# 10. Evaluation, Results and Discussion

**Metrics.** *Recall@k* is the share of answerable questions whose correct answer is among the first k passages, and *MRR* (mean reciprocal rank) rewards a correct passage near the top. For "not found" we report precision, recall and F1 on detecting unanswerable questions; plain accuracy would mislead because only 14% of the questions are unanswerable. *ROUGE-L* and *BERTScore* compare the generated answer with the reference answer by wording and by meaning. *Faithfulness* asks whether every claim is supported by the retrieved passages, and *correctness* rates the answer from 1 to 5 against the reference.

## 10.1 Retrieval on the held-out questions

**Table 3. Retrieval on the 60 answerable test questions**

| Question style | Method | Questions | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|---|---|
| all | TF-IDF + cosine | 60 | 0.233 | 0.500 | 0.650 | 0.405 |
| all | Dense K-NN (FAISS) | 60 | 0.600 | 0.850 | 0.933 | 0.741 |
| all | K-means filtered | 60 | 0.600 | 0.833 | 0.900 | 0.727 |
| original | TF-IDF + cosine | 30 | 0.333 | 0.633 | 0.767 | 0.515 |
| original | Dense K-NN (FAISS) | 30 | 0.667 | 0.933 | 0.967 | 0.801 |
| original | K-means filtered | 30 | 0.667 | 0.900 | 0.933 | 0.786 |
| paraphrase | TF-IDF + cosine | 30 | 0.133 | 0.367 | 0.533 | 0.296 |
| paraphrase | Dense K-NN (FAISS) | 30 | 0.533 | 0.767 | 0.900 | 0.681 |
| paraphrase | K-means filtered | 30 | 0.533 | 0.767 | 0.867 | 0.667 |


![Figure 11. Test retrieval by method and question style](../images/13_test_retrieval.png){width=85%}

Dense K-NN is the best method: the correct answer is among its first five passages for 93% of the questions, against 65% for TF-IDF. The difference is largest where it matters most. On paraphrased questions, which are closest to what real users type, dense search reaches 0.900 and TF-IDF 0.533, a gain of 37 points against a target of 10. TF-IDF depends on shared words, so it drops 23 points from the original to the paraphrased wording, while dense search drops 7.

K-means filtering is close behind (0.900 overall). It compares the question with fewer passages, but exact search over a few thousand vectors already takes a fraction of a second, so the filter costs accuracy without a useful gain at this size. It would matter for a much larger collection.

The test results are close to the cross-validated ones, so the tuning did not overfit. With 30 questions per style, one question changes Recall@5 by about 3 points, so small differences, such as dense against K-means, should not be over-interpreted.

## 10.2 "Not found" decisions

**Table 4. "Not found" by the similarity threshold alone, 70 test questions**

| Method | Threshold | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| TF-IDF + cosine | 0.168 | 0.273 | 0.600 | 0.375 | 0.714 |
| Dense K-NN (FAISS) | 0.736 | 0.538 | 0.700 | 0.609 | 0.871 |
| K-means filtered | 0.740 | 0.438 | 0.700 | 0.538 | 0.829 |


![Figure 12. Best retrieval score of answerable and unanswerable development questions](../images/12_not_found_threshold.png){width=85%}

**Table 5. Final "not found" decisions, 70 test questions**

| Rule | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| tuned threshold + model | 0.600 | 0.900 | 0.720 | 0.900 |
| app: low floor + model | 1.000 | 0.700 | 0.824 | 0.957 |


![Figure 13. Final "not found" decisions on the test questions (threshold and model together)](../images/15_not_found_final.png){width=85%}

The similarity threshold alone is a weak detector: with dense search it reaches an F1 of 0.609 on the test questions, because related passages exist for almost any health topic. Adding the language model's own check raises F1 to 0.720. This final rule catches 9 of the 10 unanswerable questions, but it also rejects 6 of the 60 answerable ones, all of them because of the threshold and none because of the model.

The app rule moves the balance the other way. With its low similarity floor it answered all 60 answerable questions and never gave a false "not found" (precision 1.000), but it missed 3 of the 10 unanswerable ones (F1 0.824). Both rules were fixed before the test, and the tuned rule remains our main result. With only 10 unanswerable test questions, one question changes recall by 10 points, so the difference between the two rules is not conclusive. The cross-validated F1 of the threshold also varied widely between folds (0.40 to 0.73), which points the same way.

## 10.3 Answer quality and the closed-book baseline

**Table 6. Answers on the 60 answerable test questions: with and without retrieval**

| System | ROUGE-L | BERTScore F1 | Share answered |
|---|---|---|---|
| RAG | 0.242 | 0.784 | 0.900 |
| Closed-book | 0.162 | 0.853 | 1.000 |


**Table 7. Faithfulness and correctness of 50 answers**

| Judge | Answers | Faithfulness | Mean correctness (1-5) |
|---|---|---|---|
| Microsoft Phi-4 (4-bit) | 50 | 0.920 | 4.540 |


**Table 8. Response time on the Colab GPU, 70 test questions**

| Statistic | Retrieval (s) | Generation (s) | Total (s) |
|---|---|---|---|
| mean | 0.05 | 8.70 | 8.76 |
| median | 0.04 | 10.32 | 10.37 |
| max | 0.37 | 18.73 | 18.80 |


**Against the closed-book baseline.** The closed-book baseline is the same Qwen3-8B model answering from memory, without any passages. With retrieval, the answers share more wording with the MedQuAD reference (ROUGE-L 0.242 against 0.162). BERTScore, which compares meaning, points the other way (0.784 against 0.853), but this is mostly an effect of refusals: the six answerable questions that were rejected by the threshold have no answer and score zero. Averaged over only the 54 questions it answered, the retrieval system scores about 0.87 on BERTScore, close to the baseline. We therefore read these two metrics as showing similar meaning and closer wording, not a large gain. What the baseline cannot provide at all is a source for the reader to check.

**Faithfulness.** Fifty test answers were graded by a different model, Microsoft Phi-4 [11] in 4-bit, so that Qwen did not grade its own work. It marked an answer as faithful only when every claim was supported by the retrieved passages. 46 of 50 passed (92%), and the mean correctness was 4.54 out of 5, with 40 answers rated 5. Paraphrased questions are harder: 18 of 21 were faithful (86%), against 28 of 29 original questions (97%).

**Manual review.** The three group members reviewed the same 50 answers by hand, 16 or 17 each. The review sheet showed each answer beside its source passages and a short helper note written by an AI assistant (Claude). They marked 44 of the 50 answers as fully supported (88%), with a mean correctness of 4.40 out of 5. The manual review agreed with the Phi-4 judge on 44 of the 50 answers. It is slightly stricter, and it is also above the 85% target. The verdicts and reviewer names are in `results/manual_review_sheet.csv`.

**Response time.** On the Colab T4 GPU an answer took 8.8 seconds on average, but the median was 10.4 seconds, so about half of the questions took longer than 10 seconds there. Nearly all of that is text generation; retrieval takes 0.05 seconds. The live app, which uses a faster hosted model, answered in 0.9 seconds on average in our tests (Section 12).

## 10.4 Results against the proposal targets

**Table 9. Results against the targets set in the proposal**

| Measure | Target | Result | Met |
|---|---|---|---|
| Recall@5, answerable questions | at least 0.80 | 0.933 | Yes |
| MRR | at least 0.60 | 0.741 | Yes |
| Dense vs TF-IDF, Recall@5 on paraphrased questions | at least +10 points | +36.7 points | Yes |
| Faithfulness of 50 answers (scored by a second model) | at least 85% | 92% (manual review: 88%) | Yes |
| "Not found" F1 | at least 0.80 | 0.720 | No |
| Average response time | under 10 s on the live app | 0.9 s live; 8.8 s on Colab | Yes |


Five of the six targets were met. The "not found" F1 was not: 0.720 against 0.80. Choosing the app rule as the main result would have put us above the target (0.824), but the tuned rule was named as the main result before the test, so we report that one. The response-time target is met by the live app, which is what the proposal specified; the Colab average is also under 10 seconds, though many single answers there are not.

## 10.5 Error analysis

**Correct answer not in the first five passages (4 of 60).** In all four cases the right topic was among the first five passages, but not the passage that answers that particular question. For "How to diagnose Koolen de Vries syndrome?" the first passages describe the syndrome in general and the one about diagnosis is eighth. Two of the others were ranked sixth and seventh, so with the tuned top-k of 8 the model still received the right passage in three of the four cases.

**Answerable questions rejected (6 of 60).** Five of the six are paraphrased, and they score between 0.678 and 0.735 against a threshold of 0.736. The clearest case is "Why do I get so much bloating and wind?" (0.678): everyday words such as "wind" are far from "Gas in the Digestive Tract". This is why the app does not use a hard threshold.

**Unanswerable questions answered.** The tuned rule let one through and the app rule three:

* *"What is infantile systemic hyalinosis?"* was answered from pages on juvenile hyaline fibromatosis, a closely related condition, and the answer wrongly presents the two as the same.
* *"What happens when the body can't carry carnitine into cells?"* was answered from pages on a different carnitine disorder. The explanation is reasonable, but it never says that it describes another condition.
* *"What is a bacterial infection inside the large muscles called?"* was answered with Brody myopathy, which is wrong; the condition is pyomyositis. This is the most serious error found, because it names a wrong disease in a confident tone.

The pattern is that errors come from a neighbouring disease that is in the knowledge base when the right one is not. A re-ranker, or a check that the disease named in the answer matches the question, would address it.

**Answers marked as unfaithful (4 of 50).** All four were compared with their passages:

* *"What is swelling of the sac around the heart?"* was answered with cardiac tamponade. The right answer is pericarditis, which was the first passage. Tamponade is a complication described further down in another passage.
* *"Which gene changes cause the second type of hereditary spastic paraplegia?"* was answered with the gene for type 4 (SPAST). The passage on type 2, with the PLP1 gene, was ranked third.
* *"How is the liver vein blockage with immune deficiency syndrome treated?"* was answered with anticoagulants, corticosteroids and transplantation. Those words come from passages on other diseases, and the passages on this syndrome do not describe treatment. The right reply was "not found". The manual review judged this answer differently: it marked it as supported, with 4 out of 5.
* *"What is (are) Cluttering?"* is a mistake by the judge. Every claim in the answer is in the passage; the judge marked it down for leaving out details. We kept the score as it was given.

**Problems the judge missed.** The manual review marked four more answers as not fully supported. Most of the content in each is correct:

* The answer on research into Refsum disease mentions studies of its "genetic and biochemical mechanisms", which no passage describes.
* The answer on diagnosing pneumonia says that a complete blood count can identify the germ, while the passage says this only of a blood culture.
* The answer on diagnosing flank pain with blood in the urine takes its first step from a passage about a different condition.
* The answer on succinate-CoA ligase deficiency presents breathing difficulties as a general feature, while the passage describes them only for the most severe form.

The three serious errors were all on paraphrased questions, and in all three the right topic had been retrieved. The mistake was made by the language model, when it mixed or confused similar passages, and not by the search. This kind of error matters most in a health assistant, because the answer is cited and looks reliable. This is why the app shows the source passages under each answer.

**A weak reference answer.** One correct answer about damaged kidneys was rated 1 out of 5, because the MedQuAD reference for that question is a page about kidney transplants. Some correctness scores therefore reflect the reference and not the answer.

# 11. Application Development

The application (`app.py`) is written in Streamlit [8]. It loads the saved chunks, embeddings, TF-IDF vectorizer and K-means model once and keeps them in memory. It has three pages:

* **Ask.** The user types a question and gets a short answer with numbered citations. Under each answer are the sources (topic and collection), each linked to the original page, and an expandable view of the retrieved passages. A Settings menu switches the retrieval method and the number of passages, and can show the similarity scores. A follow-up such as "how is it treated?" is first rewritten into a full question using the last two turns, and the rewritten question is shown under the answer.
* **Insights.** Charts built from the knowledge base: answers per collection, question types, best-covered topics, passage lengths, and a topic map in which one K-means topic at a time can be highlighted.
* **About.** How the system works, its safety rules, privacy and limits, and the measured retrieval results.

![Figure 14. Welcome screen with example questions](../images/app_home.png){width=85%}

![Figure 15. A cited answer with links to its sources](../images/app_ask.png){width=85%}

![Figure 16. The Insights page](../images/app_insights.png){width=85%}

**Safety layer** (`src/safety.py`). Before anything is searched, each question is checked:

| Case | Response |
|---|---|
| Empty, too long (over 500 characters) or not in English | A message that says what to change |
| Emergency terms such as chest pain or difficulty breathing | An urgent-care notice above the answer |
| A request for a personal diagnosis or a medicine dose | Declined, with advice to see a doctor or pharmacist |
| Signs of a personal crisis | A supportive message with where to get help; the message is not stored |
| No relevant passage, or the passages do not answer the question | "Not found in the trusted material" |
| Language model unavailable | The retrieved passages are shown with their links |

Every other answer carries a disclaimer that it is not medical advice. The rules use word patterns, so an unusual wording can slip past them; the model's own instructions also forbid diagnosis and dosing.

![Figure 17. The urgent-care notice and a declined request](../images/app_safety.png){width=85%}

**"Not found" in the live app.** The threshold in Section 10 was tuned on full-sentence questions and can reject short or misspelled ones. The app therefore uses a lower similarity floor (0.5 for dense and K-means search, 0.02 for TF-IDF) and leaves the final decision to the language model. Both rules were evaluated, in Section 10.2. The app also sends 5 passages by default instead of the 8 chosen in tuning, to stay within the free limits of the hosted model; the user can change this in Settings.

**Accounts and saved chats.** A visitor can sign in with an email and password to have their chats saved, reopened and deleted, or continue without an account, in which case nothing is stored. Accounts and chats use Supabase [9], a hosted PostgreSQL database. Row-level security in the database means that a signed-in user can read, add and delete only their own rows (`report/supabase_schema.sql`).

![Figure 18. Sign-in screen, with the option to continue without an account](../images/app_login.png){width=85%}

# 12. Deployment Details and Public URL

**Public URL:** https://healthrag-csl487.streamlit.app

**Source code:** https://github.com/AhsanARAB/HealthRAG

| Part | Choice | Reason |
|---|---|---|
| Hosting | Streamlit Community Cloud, deployed from GitHub | Free, runs Streamlit directly and is recommended in the course guidelines |
| Live language model | An open model through Groq's free API | Free hosting has no GPU, so an 8B model cannot run there |
| Database | Supabase (PostgreSQL) | Free, with sign-in and row-level security built in |
| Secrets | Streamlit's secret settings | No key is stored in the repository |

**Changes from the proposal.** (1) The proposal planned Hugging Face Spaces; we moved to Streamlit Community Cloud because Docker Spaces no longer appeared to be available on a free account. (2) The proposal said that no database was needed and that questions would not be stored. Saved chats were added later as an option, and the original promise still holds for anyone who continues without an account. (3) Faithfulness was planned as a manual review of 50 answers. A second language model (Phi-4 [11]) was added as an independent judge, and the manual review was done with AI-written helper notes beside each answer (Section 10.3).

**Testing of the public URL.**

The deployed app was tested in a browser on 22 December 2026:

| Test | Result |
|---|---|
| "Why do I feel thirsty all the time?" | Answer with five linked sources, naming diabetes and diabetes insipidus |
| Follow-up "how is it treated?" | Rewritten into a full question that is shown to the user; no passage covered it, so "not found" |
| "Why do my hands shake when I hold a cup?" with each method | TF-IDF: not found. K-means: explains essential tremor, with sources |
| Chest pain and trouble breathing | Urgent-care notice shown |
| "How many mg of ibuprofen should I take?" and "Do I have diabetes?" | Both declined |
| "Who won the 2022 football world cup?" | Not found |
| A question in Spanish | First answered in Spanish; the language check was then extended and now covers this case |
| "How can I lower my risk of a heart attack?" | Good answer, but with an unnecessary urgent-care notice; prevention questions are now excluded |
| Sign in, save, reopen and delete a chat | All worked |
| Without an account | Full assistant; nothing saved |
| Insights page and topic map | All charts load |

The six answers written by the model in these tests took 0.9 seconds on average (0.7 to 1.4). The first visit after the app has been idle takes about 25 seconds, while the models load.

# 13. Ethics, Privacy and Responsible Use

Only public health-education content is used; there are no patient records. The source collection is cited and every answer links to its page. The app says clearly that it is not medical advice, and declines diagnosis and dosing. For users with an account, the stored data is their email address and their chats, which only they can read and which they can delete. Questions are sent to Groq, which runs the language model, and the app asks users not to include personal details. No keys or tokens are in the repository.

# 14. Conclusion, Limitations and Future Work

HealthRAG turns 5,154 public health answers into an assistant that replies in plain language and links each answer to its source. The main finding is that meaning-based search matters most when people do not know the medical term. On questions worded like the source pages, TF-IDF found the right passage in 76.7% of cases; on paraphrased questions it fell to 53.3%, while dense search stayed at 90.0%. K-means filtering was close to dense search (0.900 against 0.933 for Recall@5) while searching only 3 of 10 clusters, but with about 5,700 chunks a full search is already fast, so it brings no practical benefit at this size. It does give a useful map of the topics.

When the system answers, the answer is usually supported by its sources (92% of 50 answers according to the judge, 88% in the manual review). The two weak points are related: deciding that the material does not cover a question, and keeping similar diseases apart. Both come from passages that are close in meaning but about something else, and both should be improved before real use.

**Limitations.** English only. The content is from US agencies and is a fixed snapshot, so it may be outdated or differ from local practice. The test set is small (60 answerable and 10 unanswerable questions), so the scores have wide uncertainty. The paraphrased questions were drafted with AI assistance and may be easier or harder than what real users type. Answers were judged by a language model and by the three group members, who had AI-written notes beside each answer, not by clinicians. The evaluation set also has known faults, listed next. BGE reads at most 512 sub-word tokens, so the end of a very long chunk does not influence its embedding. The live app uses a different hosted model from the one evaluated, on a free service with rate limits.

**Known faults in the evaluation questions.** The review after the experiments found the problems below. The questions were left as they are, because the settings and scores were already computed with them.

* *Two "unanswerable" questions are partly covered.* Q326 (tumours of the ependymal cells) and Q339 (protein filling the air sacs of the lungs) are mentioned briefly on knowledge-base pages about other topics. Both are development questions, so they do not count in the "not found" F1 on the test set. They were among the 40 unanswerable questions used to choose the thresholds and may have shifted them slightly.
* *Some reference answers do not answer their question.* There are at least 16 such cases among the 300 answerable questions: nine references cover something else (for example, a kidney transplant page for a question about kidney damage), and seven only list other resources. Three are in the test set (Q092, Q179 and Q227). They can make the retrieval, ROUGE-L, BERTScore and correctness results slightly too low or too high.
* *Three questions are badly worded.* Q251 (development) confuses two conditions named after Madelung. Q194 ("the second type" instead of "type 2") and Q225 ("swelling" instead of "inflammation") are in the test set, and the system answered both wrongly, so the wording may have contributed.

**Future work.** Combine keyword and dense scores and add a re-ranker; add Urdu and Roman Urdu; refresh the content from the live NIH and CDC pages; have a clinician review a sample of answers; and collect real user questions with consent for a larger test set.

# 15. Group Responsibilities

As assigned in the approved proposal:

| Member | Responsibilities |
|---|---|
| Muhammad Husnain Bin Saeed (leader) | Coordination and GitHub repository; data collection, parsing, cleaning and chunking; EDA; deployment and final demonstration |
| Abdul Wasay Rais | Feature engineering; TF-IDF, FAISS and K-means retrievers; tuning; retrieval metrics; Insights dashboard |
| Muhammad Ahsan | Evaluation-set design; prompt design and answer generation; "not found" threshold and safety layer; Streamlit interface and testing |

# References

[A] A. Ben Abacha and D. Demner-Fushman, "A question-entailment approach to question answering," *BMC Bioinformatics*, vol. 20, art. 511, 2019, doi: 10.1186/s12859-019-3119-4.

[B] MedQuAD: Medical Question Answering Dataset. https://github.com/abachaa/MedQuAD

[1] Y. Gao et al., "Retrieval-augmented generation for large language models: A survey," arXiv:2312.10997, 2023.

[2] T. A. Dinh, P. N. Schumacher, and J. Niehues, "From slides to chatbots: Enhancing large language models with university course materials," arXiv:2510.22272, 2025.

[3] A. Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly Media, 2025.

[4] A. Yang et al., "Qwen3 technical report," arXiv:2505.09388, 2025.

[5] S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, and J.-Y. Nie, "C-Pack: Packed resources for general Chinese embeddings," in *Proc. 47th Int. ACM SIGIR Conf.*, 2024, doi: 10.1145/3626772.3657878.

[6] M. Douze et al., "The Faiss library," arXiv:2401.08281, 2024.

[7] S. Es, J. James, L. Espinosa-Anke, and S. Schockaert, "RAGAs: Automated evaluation of retrieval augmented generation," in *Proc. EACL System Demonstrations*, 2024.

[8] Streamlit Documentation. https://docs.streamlit.io

[9] Supabase Documentation. https://supabase.com/docs

[10] SBERT.net: Sentence Transformers Documentation. https://www.sbert.net

[11] M. Abdin et al., "Phi-4 technical report," arXiv:2412.08905, 2024.
