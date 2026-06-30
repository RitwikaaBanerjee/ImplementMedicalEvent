# Medical Event Extraction (NER)

This project implements a Named Entity Recognition (NER) system for extracting medical events, specifically disease mentions, from text. It utilizes the pre-trained **BioBERT** model combined with a **Conditional Random Field (CRF)** layer, implemented in PyTorch.

## Overview

The Jupyter Notebook (`Implement_medical_event.ipynb`) demonstrates the end-to-end process of:
1.  **Downloading Data**: Fetching the NCBI Disease corpus (train, dev, and test sets) in CoNLL format directly from the official repository.
2.  **Preprocessing**: Reading the CoNLL format, tokenizing the text using the BioBERT tokenizer (`dmis-lab/biobert-base-cased-v1.1`), and properly aligning token labels to account for sub-word tokenization.
3.  **Dataset Creation**: Building a custom PyTorch `Dataset` (`NERDataset`) and `DataLoader` for efficient batching.
4.  **Modeling**: Constructing a custom `BertCRF` neural network architecture. This model passes text through BioBERT, applies dropout and a linear classifier, and finally uses a CRF layer to decode the optimal sequence of tags.
5.  **Training**: Fine-tuning the model using PyTorch and the AdamW optimizer. *Note: The notebook currently trains on a subset of the data (fast mode) for demonstration purposes.*
6.  **Evaluation**: Evaluating the model's performance on the validation set using the `seqeval` library to compute precision, recall, and F1-score for the extracted entities (B-Disease, I-Disease).

## Dependencies

The project requires the following Python libraries:
- `torch`
- `transformers`
- `pytorch-crf`
- `seqeval`
- `requests`

You can install the required dependencies using pip:
```bash
pip install torch transformers pytorch-crf seqeval requests
```

## Dataset

The model is trained and evaluated on the **NCBI Disease corpus**. It is a collection of 793 PubMed abstracts fully annotated at the mention and concept level to serve as a research resource for the biomedical natural language processing community. The dataset files (`train.tsv`, `devel.tsv`, `test.tsv`) are automatically downloaded when running the notebook.

## Model Architecture

-   **Base Representation**: `dmis-lab/biobert-base-cased-v1.1` (BioBERT). BioBERT is a domain-specific language representation model pre-trained on large-scale biomedical corpora, making it highly effective for biomedical text mining tasks.
-   **Sequence Labeling**: A Conditional Random Field (CRF) layer (`torchcrf.CRF`) is added on top of BioBERT. The CRF layer learns the transition probabilities between different entity tags (e.g., ensuring an `I-Disease` tag logically follows a `B-Disease` tag), which generally improves structured prediction tasks like NER compared to independent token classification.

## Usage

1. Open the notebook in a Jupyter environment (like Google Colab, JupyterLab, or VS Code).
2. Ensure you have a GPU available and configured for PyTorch to accelerate the training process.
3. Run the cells sequentially to install dependencies, download the dataset, build the model, and evaluate its performance.
