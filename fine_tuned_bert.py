import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score

# ========== 第1步：加载数据集 ==========
print("Loading dataset...")
# 加载完整训练集，然后自己分割
dataset = load_dataset("imdb", split="train")
dataset = dataset.shuffle(seed=42) #打乱数据集

# 检查标签分布
labels = dataset["label"]
print(f"Total samples: {len(labels)}")
print(f"Positive (1): {sum(labels)}")
print(f"Negative (0): {len(labels) - sum(labels)}")

# 取前5000条
dataset = dataset.select(range(5000))
labels = dataset["label"]
#显示分割后的标签分布
print(f"\nAfter selecting 5000:")
print(f"Positive (1): {sum(labels)}")
print(f"Negative (0): {len(labels) - sum(labels)}")

# ========== 第2步：加载 tokenizer 和模型 ==========
print("Loading model and tokenizer...")
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# ========== 第3步：数据预处理 ==========
print("Preprocessing data...")
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

tokenized_dataset = dataset.map(tokenize_function, batched=True)
# 用 stratify 保证正负样本比例一致
tokenized_dataset = tokenized_dataset.train_test_split(test_size=0.2, stratify_by_column="label")

# 检查分割后的分布
print("\n训练集标签分布:")
train_labels = tokenized_dataset["train"]["label"]
print(f"Positive: {sum(train_labels)}, Negative: {len(train_labels) - sum(train_labels)}")

print("\n测试集标签分布:")
test_labels = tokenized_dataset["test"]["label"]
print(f"Positive: {sum(test_labels)}, Negative: {len(test_labels) - sum(test_labels)}")

# ========== 第4步：定义评估函数 ==========
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = torch.argmax(torch.tensor(logits), dim=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions)
    }

# ========== 第5步：设置训练参数 ==========
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,#训练集5000条不多，3个epoch足够
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    warmup_steps=50,
    weight_decay=0.01,
    report_to="tensorboard",
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)

# ========== 第6步：创建 Trainer ==========
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    compute_metrics=compute_metrics,
)

# ========== 第7步：开始训练 ==========
print("\nStarting training...")
trainer.train()

# ========== 第8步：评估 ==========
print("Evaluating...")
results = trainer.evaluate()
print(f"Final Results: {results}")

# ========== 第9步：保存模型 ==========
print("Saving model...")
model.save_pretrained("./fine_tuned_bert")
tokenizer.save_pretrained("./fine_tuned_bert")
print("Done!")