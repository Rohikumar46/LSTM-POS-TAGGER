# Usage: python train.py <train.conllu path> <model_path to save the model>
# Example: python train.py home/lstm/dataset/train.conllu home/lstm/models
# This will train the model and save it to the specified model folder
# Output: out_train.txt will be saved in the current directory with training evaluation results

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from collections import Counter
import argparse
import os

# Set device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


def read_conllu(path):
    """Read CoNLL-U format file and extract sentences with words and POS tags."""
    sentences = []
    sentence = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or line.strip() == "":
                if sentence:
                    sentences.append(sentence)
                    sentence = []
                continue

            parts = line.strip().split("\t")
            word = parts[1]
            pos = parts[3]
            sentence.append((word, pos))

    return sentences


class POSDataset(Dataset):
    """Dataset class for POS tagging."""
    def __init__(self, sentences, word2idx, tag2idx):
        self.sentences = sentences
        self.word2idx = word2idx
        self.tag2idx = tag2idx

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        words = [self.word2idx.get(word, self.word2idx["<UNK>"]) for word, _ in sentence]
        tags = [self.tag2idx[tag] for _, tag in sentence]
        return torch.tensor(words), torch.tensor(tags)


def collate_fn(batch):
    """Collate function for DataLoader to pad sequences."""
    words, tags = zip(*batch)
    words = nn.utils.rnn.pad_sequence(words, batch_first=True)
    tags = nn.utils.rnn.pad_sequence(tags, batch_first=True)
    return words, tags


class BiLSTMPOSTagger(nn.Module):
    """Bidirectional LSTM POS Tagger model."""
    def __init__(self, vocab_size, tagset_size, embedding_dim=100, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, tagset_size)

    def forward(self, x):
        x = self.embedding(x)
        lstm_out, _ = self.lstm(x)
        logits = self.fc(lstm_out)
        return logits


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0

    for words, tags in train_loader:
        words, tags = words.to(device), tags.to(device)

        optimizer.zero_grad()
        outputs = model(words)

        loss = criterion(outputs.view(-1, outputs.shape[-1]), tags.view(-1))
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def evaluate(model, loader, device):
    """Evaluate the model on a given data loader."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for words, tags in loader:
            words, tags = words.to(device), tags.to(device)
            outputs = model(words)
            preds = outputs.argmax(dim=-1)

            preds = preds.view(-1)
            tags = tags.view(-1)

            mask = tags != 0  # Ignore PAD tokens

            filtered_preds = preds[mask].cpu().tolist()
            filtered_labels = tags[mask].cpu().tolist()

            all_preds.extend(filtered_preds)
            all_labels.extend(filtered_labels)

    return accuracy_score(all_labels, all_preds)


def main():
    parser = argparse.ArgumentParser(description='Train BiLSTM POS Tagger')
    parser.add_argument('dataset', type=str,
                        help='Path to the training dataset (CoNLL-U format)')
    parser.add_argument('model_folder', type=str,
                        help='Folder path to save the trained model')
    parser.add_argument('--epochs', type=int, default=5,
                        help='Number of training epochs (default: 5)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training (default: 32)')
    parser.add_argument('--embedding_dim', type=int, default=100,
                        help='Embedding dimension (default: 100)')
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='LSTM hidden dimension (default: 128)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    
    args = parser.parse_args()

    # Load training data
    print(f"Loading training data from {args.dataset}...")
    train_data = read_conllu(args.dataset)
    print(f"Train sentences: {len(train_data)}")

    # Build vocabulary and tag set
    print("Building vocabulary...")
    word_counter = Counter()
    tag_counter = Counter()

    for sentence in train_data:
        for word, tag in sentence:
            word_counter[word] += 1
            tag_counter[tag] += 1

    word2idx = {"<PAD>": 0, "<UNK>": 1}
    tag2idx = {}

    for word in word_counter:
        word2idx[word] = len(word2idx)

    for tag in tag_counter:
        tag2idx[tag] = len(tag2idx)

    idx2tag = {v: k for k, v in tag2idx.items()}

    print(f"Vocabulary size: {len(word2idx)}")
    print(f"Number of POS tags: {len(tag2idx)}")

    # Create dataset and dataloader
    train_dataset = POSDataset(train_data, word2idx, tag2idx)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    # Initialize model
    model = BiLSTMPOSTagger(len(word2idx), len(tag2idx), 
                           embedding_dim=args.embedding_dim, 
                           hidden_dim=args.hidden_dim).to(DEVICE)

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    print("-" * 40)

    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        train_acc = evaluate(model, train_loader, DEVICE)

        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"Loss: {loss:.4f}")
        print(f"Training Accuracy: {train_acc:.4f}")
        print("-" * 40)

    # Save training evaluation to out_train.txt
    print("\nEvaluating on training set for output file...")
    train_acc_final = evaluate(model, train_loader, DEVICE)
    
    output_path = os.path.join(os.getcwd(), "out_train.txt")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f"Training Accuracy: {train_acc_final:.4f}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Model trained for {args.epochs} epochs\n")
        f.write(f"Final Loss: {loss:.4f}\n")
        f.write(f"Vocabulary size: {len(word2idx)}\n")
        f.write(f"Number of POS tags: {len(tag2idx)}\n")
    
    print(f"Training results saved to {output_path}")

    # Create model folder if it doesn't exist
    os.makedirs(args.model_folder, exist_ok=True)
    
    # Save model and vocabularies
    model_path = os.path.join(args.model_folder, "model.pth")
    print(f"\nSaving model to {model_path}...")
    save_dict = {
        'model_state_dict': model.state_dict(),
        'word2idx': word2idx,
        'tag2idx': tag2idx,
        'idx2tag': idx2tag,
        'embedding_dim': args.embedding_dim,
        'hidden_dim': args.hidden_dim
    }
    torch.save(save_dict, model_path)
    print("Model saved successfully!")


if __name__ == "__main__":
    main()
