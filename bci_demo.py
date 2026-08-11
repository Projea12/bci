import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

WORDS = ["LEFT", "RIGHT", "STOP", "GO"]
SAMPLE_RATE = 256
N_SAMPLES = 256
N_CHANNELS = 8
RNG = np.random.default_rng(42)

# Each word dominates a distinct band: theta / alpha / beta / broadband
WORD_PROFILES = {
    "LEFT":  {"theta": 3.0, "alpha": 0.2, "beta": 0.1},
    "RIGHT": {"theta": 0.1, "alpha": 3.0, "beta": 0.2},
    "STOP":  {"theta": 0.2, "alpha": 0.1, "beta": 3.0},
    "GO":    {"theta": 1.5, "alpha": 1.5, "beta": 1.5},
}
BAND_FREQS = {"theta": 6.0, "alpha": 10.0, "beta": 20.0}

def generate_signal(word: str) -> np.ndarray:
    t = np.linspace(0, 1, N_SAMPLES)
    signal = np.zeros((N_CHANNELS, N_SAMPLES))
    profile = WORD_PROFILES[word]
    for ch in range(N_CHANNELS):
        for band, amp in profile.items():
            freq = BAND_FREQS[band]
            phase = RNG.uniform(0, 2 * np.pi)
            signal[ch] += amp * np.sin(2 * np.pi * freq * t + phase)
        signal[ch] += RNG.normal(0, 0.4, N_SAMPLES)
    return signal

def bandpower(channel: np.ndarray, low: float, high: float) -> float:
    fft = np.abs(np.fft.rfft(channel)) ** 2
    freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0 / SAMPLE_RATE)
    idx = (freqs >= low) & (freqs <= high)
    return float(np.mean(fft[idx]))

def extract_features(signal: np.ndarray) -> np.ndarray:
    bands = [(4, 8), (8, 13), (13, 30)]
    features = []
    for ch in range(N_CHANNELS):
        for low, high in bands:
            features.append(bandpower(signal[ch], low, high))
    return np.array(features)

def build_dataset(n_per_word: int = 200):
    X, y = [], []
    for label, word in enumerate(WORDS):
        for _ in range(n_per_word):
            sig = generate_signal(word)
            X.append(extract_features(sig))
            y.append(label)
    return np.array(X), np.array(y)

def train_classifier():
    X, y = build_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    return clf, acc

def decode(clf, signal: np.ndarray):
    feats = extract_features(signal).reshape(1, -1)
    pred = clf.predict(feats)[0]
    proba = clf.predict_proba(feats)[0][pred]
    return WORDS[pred], proba

def bar(value: float, width: int = 20) -> str:
    filled = int(value * width)
    return "█" * filled + "░" * (width - filled)

def run_demo(clf):
    print("\n" + "=" * 52)
    print("        BCI SIGNAL DECODER — DEMO")
    print("=" * 52)
    correct = 0
    for i in range(10):
        true_word = WORDS[RNG.integers(len(WORDS))]
        signal = generate_signal(true_word)
        pred_word, confidence = decode(clf, signal)
        ok = "✓" if pred_word == true_word else "✗"
        if pred_word == true_word:
            correct += 1
        b = bar(confidence)
        print(f"\nTrial {i+1:2d} | Brain thinking: {true_word:<5}")
        print(f"         SIGNAL → [{b}] → WORD: {pred_word} ({confidence:.0%}) {ok}")
    print("\n" + "=" * 52)
    print(f"  Accuracy: {correct}/10 trials correct")
    print("=" * 52 + "\n")

if __name__ == "__main__":
    print("Training classifier on synthetic EEG data...")
    clf, test_acc = train_classifier()
    print(f"Model ready — test accuracy: {test_acc:.1%}")
    run_demo(clf)
