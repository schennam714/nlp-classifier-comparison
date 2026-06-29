## NLP Model Comparison for Short Text News Classification

```bash
python3 -m pip install -r requirements.txt

python3 -m src.data

python3 -m unittest discover -s tests -p 'test_*.py' -v

python3 -m src.train_tfidf

python3 -m src.train_static_embeddings

python3 -m src.train_lstm --epochs 5 --batch-size 128

python3 -m src.train_distilbert --epochs 2 --train-batch-size 32 --eval-batch-size 64

python3 -m src.eval_zeroshot --batch-size 16

python3 -m src.analysis --error-model distilbert_finetuned --confusion-model distilbert_finetuned

cat results/results_table.csv
```
