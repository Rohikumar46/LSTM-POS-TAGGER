# Usage: python eval.py <test.conllu path> <model_path to load>
# Example: python eval.py home/lstm/dataset/test.conllu home/lstm/models
# This will evaluate the model on the test dataset
# Output: out_eval.txt will be saved in the current directory with evaluation results

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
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


def evaluate(model, loader, device, idx2tag, test_data):
    """Evaluate the model on test set and return predictions."""
    model.eval()
    all_preds = []
    all_labels = []
    all_pred_tags = []
    all_true_tags = []

    with torch.no_grad():
        for batch_idx, (words, tags) in enumerate(loader):
            words, tags = words.to(device), tags.to(device)
            outputs = model(words)
            preds = outputs.argmax(dim=-1)

            # For accuracy calculation
            preds_flat = preds.view(-1)
            tags_flat = tags.view(-1)
            mask = tags_flat != 0  # Ignore PAD tokens

            filtered_preds = preds_flat[mask].cpu().tolist()
            filtered_labels = tags_flat[mask].cpu().tolist()

            all_preds.extend(filtered_preds)
            all_labels.extend(filtered_labels)

            # For detailed output
            for i in range(words.size(0)):
                seq_len = (tags[i] != 0).sum().item()
                pred_tags = [idx2tag[p.item()] for p in preds[i][:seq_len]]
                true_tags = [idx2tag[t.item()] for t in tags[i][:seq_len]]
                all_pred_tags.append(pred_tags)
                all_true_tags.append(true_tags)

    accuracy = accuracy_score(all_labels, all_preds)
    return accuracy, all_pred_tags, all_true_tags


def main():
    parser = argparse.ArgumentParser(description='Evaluate BiLSTM POS Tagger')
    parser.add_argument('dataset', type=str,
                        help='Path to the test dataset (CoNLL-U format)')
    parser.add_argument('model_folder', type=str,
                        help='Folder path containing the trained model')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation (default: 32)')
    
    args = parser.parse_args()

    # Load test data
    print(f"Loading test data from {args.dataset}...")
    test_data = read_conllu(args.dataset)
    print(f"Test sentences: {len(test_data)}")

    # Load model and vocabularies
    model_path = os.path.join(args.model_folder, "model.pth")
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=DEVICE)
    
    word2idx = checkpoint['word2idx']
    tag2idx = checkpoint['tag2idx']
    idx2tag = checkpoint['idx2tag']
    embedding_dim = checkpoint['embedding_dim']
    hidden_dim = checkpoint['hidden_dim']

    print(f"Vocabulary size: {len(word2idx)}")
    print(f"Number of POS tags: {len(tag2idx)}")

    # Create dataset and dataloader
    test_dataset = POSDataset(test_data, word2idx, tag2idx)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collate_fn)

    # Initialize and load model
    model = BiLSTMPOSTagger(len(word2idx), len(tag2idx), 
                           embedding_dim=embedding_dim, 
                           hidden_dim=hidden_dim).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Evaluate
    print("\nEvaluating model on test set...")
    test_acc, pred_tags, true_tags = evaluate(model, test_loader, DEVICE, idx2tag, test_data)

    print(f"\nTest Accuracy: {test_acc:.4f}")
    print("-" * 40)

    # Save results to output file in current working directory
    output_path = os.path.join(os.getcwd(), "out_eval.txt")
    
    print(f"\nSaving results to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f"Test Accuracy: {test_acc:.4f}\n")
        f.write("=" * 60 + "\n\n")
        
        # Only save first 20 sentences to keep file manageable
        for sent_idx, (sentence, pred, true) in enumerate(zip(test_data[:20], pred_tags[:20], true_tags[:20])):
            f.write(f"Sentence {sent_idx + 1}:\n")
            f.write("-" * 60 + "\n")
            f.write(f"{'Word':<20} {'True Tag':<15} {'Predicted Tag':<15}\n")
            f.write("-" * 60 + "\n")
            
            for (word, _), pred_tag, true_tag in zip(sentence, pred, true):
                match = "✓" if pred_tag == true_tag else "✗"
                f.write(f"{word:<20} {true_tag:<15} {pred_tag:<15} {match}\n")
            
            f.write("\n")
        
        if len(test_data) > 20:
            f.write(f"\n... and {len(test_data) - 20} more sentences (showing first 20 only)\n")

    print(f"Results saved successfully to {output_path}")
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
