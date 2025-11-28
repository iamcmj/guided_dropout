# SFT and DPO Training Pipeline with Guided Dropout

This project demonstrates a pipeline for fine-tuning a Llama-3.2-1B model using Supervised Fine-Tuning (SFT) and a custom dropout technique called Guided Dropout. The fine-tuned model is then evaluated against the base model.

## Project Overview

The core idea of this project is to improve the performance of a pre-trained language model on specific tasks by fine-tuning it on a curated dataset. This project explores the use of SFT and a novel dropout method to guide the fine-tuning process.

The pipeline consists of the following steps:
1.  **Setup**: Preparing the environment and installing necessary packages.
2.  **Model Loading**: Loading the `meta-llama/Llama-3.2-1B` model.
3.  **Dataset Preparation**: Combining and formatting data from three different datasets:
    *   `yahma/alpaca-cleaned`
    *   `garage-bAInd/Open-Platypus`
    *   `teknium/GPTeacher-General-Instruct`
4.  **Guided Dropout**: Calculating Fisher information to determine dropout probabilities for different layers of the model. This allows for a more targeted regularization during fine-tuning.
5.  **Supervised Fine-Tuning (SFT)**: Fine-tuning the model on the prepared dataset using the custom Guided Dropout masks.
6.  **Evaluation**: Comparing the performance of the fine-tuned model against the base model using a judge model and a separate evaluation dataset.

## Getting Started

### Prerequisites

Make sure you have Python 3.x and `pip` installed.

### Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  Install the required packages from the notebook `final_project.ipynb`. A `requirements.txt` file can be generated from the notebook for easier installation. The key packages are:
    *   `torch`
    *   `transformers`
    *   `datasets`
    *   `accelerate`
    *   `ipywidgets`

### Running the Project

The entire pipeline is detailed in the `final_project.ipynb` Jupyter Notebook. You can run the cells in the notebook sequentially to reproduce the results.

1.  **Start Jupyter Notebook**:
    ```bash
    jupyter notebook
    ```

2.  Open `final_project.ipynb` and execute the cells.

## Methodology

### Guided Dropout

A key innovation in this project is the use of **Guided Dropout**. Instead of using a uniform dropout rate, this method calculates the Fisher information for each parameter in the model. The Fisher information provides an estimate of the importance of each parameter.

The dropout probabilities are then set inversely proportional to the parameter importance. This means that more important parameters are less likely to be dropped out, preserving the knowledge learned during pre-training.

The process is as follows:
1.  Compute the Fisher information for the model parameters using a sample of the training data.
2.  Calculate dropout probabilities based on the Fisher information.
3.  Apply the dropout masks to the model before starting the fine-tuning process.

### Evaluation

The evaluation is performed by comparing the responses of the fine-tuned model and the base model to a set of instructions. A separate "judge" model (`meta-llama/Llama-3.2-1B`) is used to score the responses based on several criteria, including:

*   Objectivity
*   Instruction Following
*   Specificity
*   Clarity
*   Accuracy
*   Helpfulness

The judge model provides a score indicating which model's response is better, or if they are comparable.

## Models and Datasets

*   **Base Model**: `meta-llama/Llama-3.2-1B`
*   **Training Datasets**:
    *   `yahma/alpaca-cleaned`
    *   `garage-bAInd/Open-Platypus`
    *   `teknium/GPTeacher-General-Instruct`
*   **Evaluation Dataset**: `tatsu-lab/alpaca_eval`

---
*This README was generated based on the `final_project.ipynb` notebook.*
