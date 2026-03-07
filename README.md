# BERT Fine-tuning for Sentiment Analysis

Fine-tuning DistilBERT on IMDB dataset for binary sentiment classification.

## Results
- Accuracy: 84.4%
- F1 Score: 84.3%
<img width="2410" height="83" alt="image" src="https://github.com/user-attachments/assets/d6da2557-51d6-41c5-982a-9e72287277d3" />


## Requirements
Install dependencies:

```bash
pip install -r requirements.txt
```
Or install manually:
```bash
pip install torch>=2.0.0 transformers>=4.30.0 datasets>=2.14.0 scikit-learn>=1.3.0
```

## Usage
```bash
python fine_tuned_bert.py

```
## Dataset
IMDB Movie Reviews (5000 samples)

## Model
DistilBERT-base-uncased
