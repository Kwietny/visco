"""Put next to src/ and viscoelastic_model.joblib, then run: streamlit run app.py"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import rdkit.Chem as Chem


sys.path.insert(0, str(Path(__file__).parent / "src"))
from modules.benchmark import augment, add_physiochemical

PARTS = ["surfactant1", "surfactant2", "additive1", "additive2"]
SMILES = [f"smiles_{p}" for p in PARTS]


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "viscoelastic_model.joblib")


def predict(row):
    model = load_model()
    meta = [f"{kind}_{p}" for p in PARTS for kind in ("id", "type") if not (kind == "type" and "additive" in p)]
    aug = augment(pd.DataFrame([{**dict.fromkeys(meta, np.nan), **row}])).drop(columns=meta)
    phys = add_physiochemical(aug, columns=SMILES).drop(columns=SMILES)
    return float(model.predict_proba(phys[model.feature_names_in_])[:, 1].mean())


def valid_smiles(text):
    return Chem.MolFromSmiles(text) is not None


st.title("Is it viscoelastic?")
st.markdown(
    "<style>[data-testid='stNumberInputStepUp'],"
    "[data-testid='stNumberInputStepDown']{display:none;}</style>",
    unsafe_allow_html=True,
)

with st.form("formulation"):
    row = {}
    for part in PARTS:
        label = f"{part[:-1].capitalize()} {part[-1]}"
        left, right = st.columns([3, 1])
        smiles = left.text_input(f"{label} SMILES" + ("" if part == "surfactant1" else " (optional)"),
                                 key=f"s_{part}")
        row[f"smiles_{part}"] = smiles.strip() or np.nan
        row[f"c_{part}"] = right.number_input("Conc. (mM)", min_value=0.0, key=f"c_{part}")
    row["temperature"] = st.number_input("Temperature (°C)", value=20.0)
    submitted = st.form_submit_button("Check", type="primary")

if submitted:
    errors = []
    for part in PARTS:
        label = f"{part[:-1].capitalize()} {part[-1]}"
        smiles, conc = row[f"smiles_{part}"], row[f"c_{part}"]
        if pd.isna(smiles):
            if part == "surfactant1":
                errors.append(f"Enter a SMILES for {label}.")
            elif conc > 0:
                errors.append(f"{label} has a concentration but no SMILES.")
        elif not valid_smiles(smiles):
            errors.append(f"The SMILES for {label} is not valid.")
        elif conc == 0:
            errors.append(f"Enter a concentration for {label}.")

    if errors:
        st.error("\n\n".join(errors))
    else:
        score = predict(row)
        if score >= 0.5:
            st.success(f"Yes, likely viscoelastic (score {score:.2f})")
        else:
            st.warning(f"No, likely not viscoelastic (score {score:.2f})")