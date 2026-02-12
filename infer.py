# Usage: python infer.py <model_path to load>
# Example: python infer.py home/lstm/models
# This will load the model and allow you to interactively enter sentences for POS tagging
# Type 'quit' or 'exit' to stop

import torch
import torch.nn as nn
import argparse
import os

# Set device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def predict_sentence(model, sentence, word2idx, idx2tag, device):
    """Predict POS tags for a sentence."""
    model.eval()
    
    # Tokenize sentence (simple split by whitespace)
    words = sentence.strip().split()
    
    # Convert words to indices
    word_indices = [word2idx.get(word, word2idx["<UNK>"]) for word in words]
    
    # Convert to tensor and add batch dimension
    word_tensor = torch.tensor(word_indices).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(word_tensor)
        predictions = outputs.argmax(dim=-1).squeeze(0)
    
    # Convert predictions to tags
    predicted_tags = [idx2tag[pred.item()] for pred in predictions]
    
    return words, predicted_tags


def main():
    parser = argparse.ArgumentParser(description='Interactive POS Tagger')
    parser.add_argument('model_folder', type=str,
                        help='Folder path containing the trained model')
    
    args = parser.parse_args()

    # Load model and vocabularies
    model_path = os.path.join(args.model_folder, "model.pth")
    print(f"Loading model from {model_path}...")
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return
    
    checkpoint = torch.load(model_path, map_location=DEVICE)
    
    word2idx = checkpoint['word2idx']
    tag2idx = checkpoint['tag2idx']
    idx2tag = checkpoint['idx2tag']
    embedding_dim = checkpoint['embedding_dim']
    hidden_dim = checkpoint['hidden_dim']

    print(f"Loaded vocabulary size: {len(word2idx)}")
    print(f"Number of POS tags: {len(tag2idx)}")

    # Initialize and load model
    model = BiLSTMPOSTagger(len(word2idx), len(tag2idx), 
                           embedding_dim=embedding_dim, 
                           hidden_dim=hidden_dim).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Model loaded successfully on {DEVICE}!")
    print("\n" + "=" * 60)
    print("Interactive POS Tagger")
    print("=" * 60)
    print("Enter a sentence to get POS tags.")
    print("Type 'quit' or 'exit' to stop.\n")

    # Interactive loop
    while True:
        try:
            # Get user input
            sentence = input("Enter sentence: ").strip()
            
            # Check for exit commands
            if sentence.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not sentence:
                print("Please enter a sentence.\n")
                continue
            
            # Predict POS tags
            words, tags = predict_sentence(model, sentence, word2idx, idx2tag, DEVICE)
            
            # Display results
            print("\n" + "-" * 60)
            print(f"{'Word':<20} {'POS Tag':<15}")
            print("-" * 60)
            for word, tag in zip(words, tags):
                print(f"{word:<20} {tag:<15}")
            print("-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
