import pandas as pd, re, nltk, joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

DATA = Path(__file__).parent / "data" / "amazon_fake_reviews.csv"
ART  = Path(__file__).resolve().parents[1] / "backend" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# Ensure NLTK stopwords (first run may download)
try: nltk.data.find('corpora/stopwords')
except: nltk.download('stopwords')
STOP = set(nltk.corpus.stopwords.words('english'))

TEXT_COL  = "text_"   # from your dataset
LABEL_COL = "label"   # CG=1 (fake), OR=0 (genuine)

def clean(t: str) -> str:
    if not isinstance(t, str): return ""
    t = t.lower()
    t = re.sub(r"https?://\S+|www\.\S+"," ", t)
    t = re.sub(r"[^a-z0-9'\s]"," ", t)
    return " ".join(w for w in t.split() if w not in STOP)

def main():
    df = pd.read_csv(DATA)
    # Keep only needed columns
    df = df[[TEXT_COL, LABEL_COL]].dropna()
    # Map labels
    df[LABEL_COL] = df[LABEL_COL].map({"CG":1, "OR":0})
    assert df[LABEL_COL].isin([0,1]).all(), "Label mapping failed (expect CG/OR)."
    # Clean
    df["clean"] = df[TEXT_COL].map(clean)

    Xtr, Xte, ytr, yte = train_test_split(
        df["clean"], df[LABEL_COL],
        test_size=0.2, random_state=42, stratify=df[LABEL_COL]
    )

    vec = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_features=100_000)
    Xtrv = vec.fit_transform(Xtr)
    Xtev = vec.transform(Xte)

    clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=300)
    clf.fit(Xtrv, ytr)

    preds = clf.predict(Xtev)
    print(classification_report(yte, preds, digits=4))

    joblib.dump(clf, ART/"model.pkl")
    joblib.dump(vec, ART/"vectorizer.pkl")
    print("Saved →", ART/"model.pkl", ART/"vectorizer.pkl")

if __name__ == "__main__":
    main()
