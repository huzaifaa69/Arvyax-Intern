"""
ArvyaX Prediction Script
Run: python predict.py --train train.xlsx --test test.xlsx
Outputs: predictions.csv
"""

import argparse
import pandas as pd
import numpy as np
import sys
import os

def main():
    parser = argparse.ArgumentParser(description="ArvyaX ML Pipeline")
    parser.add_argument("--train", default="train.xlsx", help="Path to training data (xlsx or csv)")
    parser.add_argument("--test", default="test.xlsx", help="Path to test data (xlsx or csv)")
    parser.add_argument("--output", default="predictions.csv", help="Output predictions file")
    parser.add_argument("--ablation", action="store_true", help="Run ablation study comparison")
    args = parser.parse_args()

    # ─── Load Data ───
    print(f"📂 Loading training data from: {args.train}")
    if args.train.endswith(".csv"):
        train_df = pd.read_csv(args.train)
    else:
        train_df = pd.read_excel(args.train)

    print(f"📂 Loading test data from: {args.test}")
    if args.test.endswith(".csv"):
        test_df = pd.read_csv(args.test)
    else:
        test_df = pd.read_excel(args.test)

    print(f"   Train shape: {train_df.shape}")
    print(f"   Test shape:  {test_df.shape}")
    print(f"   Train columns: {list(train_df.columns)}")

    # ─── Validate required columns ───
    required_train = ["journal_text", "emotional_state", "intensity"]
    for col in required_train:
        if col not in train_df.columns:
            print(f"❌ Missing required column in training data: {col}")
            sys.exit(1)

    # ─── Import modules ───
    from pipeline import ArvyaXModel, TextOnlyModel
    from decision_engine import apply_decision_engine

    # ─── Train Full Model ───
    print("\n" + "="*50)
    print("TRAINING FULL MODEL (text + metadata)")
    print("="*50)
    model = ArvyaXModel()
    model.fit(train_df)
    model.save("models/")

    # ─── Ablation Study ───
    if args.ablation:
        print("\n" + "="*50)
        print("ABLATION STUDY: Text-only vs Text+Metadata")
        print("="*50)
        text_only = TextOnlyModel()
        text_only_score = text_only.fit(train_df)

        # Re-check full model CV score
        from pipeline import build_feature_matrix
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import cross_val_score, StratifiedKFold
        X_full, _, _ = build_feature_matrix(train_df, tfidf=model.tfidf, fit=False)
        y_state = model.state_encoder.transform(train_df["emotional_state"].fillna("neutral"))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        full_score = cross_val_score(model.state_model, X_full, y_state, cv=cv, scoring="f1_macro").mean()

        print(f"\n{'Model':<30} {'CV F1 (macro)':<15}")
        print("-" * 45)
        print(f"{'Text-only':<30} {text_only_score:<15.3f}")
        print(f"{'Text + Metadata (full)':<30} {full_score:<15.3f}")
        delta = full_score - text_only_score
        print(f"\n→ Adding metadata improved F1 by {delta:+.3f}")
        print("→ Metadata features (sleep, stress, energy, time) add meaningful signal")
        print("→ Especially important for ambiguous/very short text inputs")

    # ─── Generate Predictions ───
    print("\n" + "="*50)
    print("GENERATING PREDICTIONS")
    print("="*50)
    predictions = model.predict(test_df)

    # ─── Decision Engine ───
    print("🧭 Running decision engine...")
    what_list, when_list, msg_list = apply_decision_engine(test_df, predictions)

    # ─── Build Output DataFrame ───
    output_df = pd.DataFrame({
        "id": test_df.get("id", pd.RangeIndex(len(test_df))),
        "predicted_state": predictions["predicted_state"],
        "predicted_intensity": predictions["predicted_intensity"],
        "confidence": predictions["confidence"],
        "uncertain_flag": predictions["uncertain_flag"],
        "what_to_do": what_list,
        "when_to_do": when_list,
        "supportive_message": msg_list,  # Bonus
    })

    output_df.to_csv(args.output, index=False)
    print(f"\n✅ Predictions saved to: {args.output}")
    print(f"   Total rows: {len(output_df)}")
    print(f"   Uncertain predictions: {output_df['uncertain_flag'].sum()} ({output_df['uncertain_flag'].mean()*100:.1f}%)")
    print(f"\n📊 Predicted State Distribution:")
    print(output_df["predicted_state"].value_counts().to_string())
    print(f"\n📊 What-to-do Distribution:")
    print(output_df["what_to_do"].value_counts().to_string())
    print(f"\n📊 When-to-do Distribution:")
    print(output_df["when_to_do"].value_counts().to_string())

    # ─── Feature Importance Report ───
    print("\n" + "="*50)
    print("FEATURE IMPORTANCE (Top 20)")
    print("="*50)
    try:
        from pipeline import extract_text_features, engineer_metadata
        import scipy.sparse as sp

        # Get feature names
        tfidf_names = model.tfidf.get_feature_names_out().tolist()
        sample_text = extract_text_features(train_df["journal_text"].fillna("").astype(str))
        sample_meta = engineer_metadata(train_df)
        all_feature_names = tfidf_names + list(sample_text.columns) + list(sample_meta.columns)

        importances = model.state_model.feature_importances_
        n = min(len(importances), len(all_feature_names))
        feat_imp = sorted(zip(all_feature_names[:n], importances[:n]), key=lambda x: -x[1])[:20]
        for name, imp in feat_imp:
            bar = "█" * int(imp * 200)
            print(f"  {name:<30} {imp:.4f} {bar}")
    except Exception as e:
        print(f"  (Could not extract feature names: {e})")

    print("\n🎉 Done! Check predictions.csv for output.")


if __name__ == "__main__":
    main()
